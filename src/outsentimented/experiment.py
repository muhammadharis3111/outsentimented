import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup

LABELS = ["negative", "neutral", "positive"]
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / os.environ.get("OUTSENTIMENTED_ARTIFACTS", "artifacts")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def read_split(name):
    frame = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    assert frame.sentence.is_unique and not frame.isna().any().any()
    return frame


def metrics(y, predicted):
    p, r, f, _ = precision_recall_fscore_support(y, predicted, labels=range(3), average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, predicted), "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "per_class": classification_report(y, predicted, labels=range(3), target_names=LABELS, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, predicted, labels=range(3)).tolist()}


def encoded(tokenizer, frame, length=128):
    enc = tokenizer(frame.sentence.tolist(), truncation=True, padding="max_length", max_length=length, return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor([LABELS.index(x) for x in frame.label]))


def probabilities(model, dataset, device="cpu"):
    model.eval()
    output = []
    losses = []
    with torch.no_grad():
        for ids, mask, labels in DataLoader(dataset, batch_size=32):
            result = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
            output.append(result.logits.softmax(-1).cpu().numpy())
            losses.extend([result.loss.item()] * len(ids))
    return np.concatenate(output), float(np.mean(losses))


def train_baseline():
    train, val = read_split("train"), read_split("validation")
    trials, best = [], -1
    begin = time.perf_counter()
    for ngram in [(1, 1), (1, 2)]:
        for c in [1.0, 4.0]:
            for weight in [None, "balanced"]:
                config = {"ngram_range": list(ngram), "C": c, "class_weight": weight, "min_df": 2, "max_features": 20000}
                model = make_pipeline(TfidfVectorizer(ngram_range=ngram, min_df=2, max_features=20000, sublinear_tf=True), LogisticRegression(C=c, class_weight=weight, max_iter=1500, random_state=42))
                start = time.perf_counter()
                model.fit(train.sentence, train.label)
                score = metrics([LABELS.index(x) for x in val.label], [LABELS.index(x) for x in model.predict(val.sentence)])
                trials.append({"config": config, "validation": score, "seconds": time.perf_counter()-start})
                if score["macro_f1"] > best:
                    best = score["macro_f1"]
                    joblib.dump(model, OUT / "models" / "baseline.joblib")
                    chosen = config
    save_json(OUT / "metrics" / "baseline_trials.json", trials)
    save_json(OUT / "metrics" / "baseline_selected.json", {"config": chosen, "validation_macro_f1": best, "search_seconds": time.perf_counter()-begin})
    print("BASELINE", best, flush=True)


def train_neural():
    seed_all()
    train, val = read_split("train"), read_split("validation")
    source = OUT / "pretrained"
    tokenizer = BertTokenizerFast.from_pretrained(source, do_lower_case=True, local_files_only=True)
    td, vd = encoded(tokenizer, train), encoded(tokenizer, val)
    specs = [("bert_lr2e-5", 2e-5, False), ("bert_lr1e-4", 1e-4, False), ("bert_frozen", 1e-3, True)]
    results = []
    for name, lr, frozen in specs:
        seed_all()
        config = BertConfig.from_pretrained(source, num_labels=3, local_files_only=True)
        model = BertForSequenceClassification.from_pretrained(source, config=config, local_files_only=True)
        model.config.id2label = dict(enumerate(LABELS))
        model.config.label2id = {x: i for i, x in enumerate(LABELS)}
        if frozen:
            for p in model.bert.parameters():
                p.requires_grad = False
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
        loader = DataLoader(td, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
        scheduler = get_linear_schedule_with_warmup(optimizer, int(len(loader)*8*.1), len(loader)*8)
        history, best, stale = [], -1, 0
        start = time.perf_counter()
        dest = OUT / "models" / name
        for epoch in range(1, 9):
            model.train()
            losses, correct, total = [], 0, 0
            for ids, mask, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                result = model(input_ids=ids, attention_mask=mask, labels=labels)
                result.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                losses.extend([result.loss.item()] * len(ids))
                correct += (result.logits.argmax(-1) == labels).sum().item()
                total += len(ids)
            probs, val_loss = probabilities(model, vd)
            score = metrics(vd.tensors[2].numpy(), probs.argmax(1))
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "train_accuracy": correct/total, "validation_loss": val_loss, "validation_accuracy": score["accuracy"], "validation_macro_f1": score["macro_f1"]})
            print(name, history[-1], flush=True)
            if score["macro_f1"] > best + 1e-8:
                best, stale, best_epoch = score["macro_f1"], 0, epoch
                model.save_pretrained(dest, safe_serialization=True)
                tokenizer.save_pretrained(dest)
            else:
                stale += 1
            save_json(OUT / "metrics" / f"{name}_history.json", history)
            if stale >= 2:
                break
        results.append({"name": name, "lr": lr, "encoder_frozen": frozen, "best_epoch": best_epoch, "validation_macro_f1": best, "seconds": time.perf_counter()-start, "parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
        save_json(OUT / "metrics" / "neural_trials.json", results)
    chosen = max((r for r in results if not r["encoder_frozen"]), key=lambda x: x["validation_macro_f1"])
    save_json(OUT / "metrics" / "neural_selected.json", chosen)


def select():
    seed_all()
    for d in ["models", "metrics", "figures", "predictions"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    if (OUT / "metrics" / "test_results.json").exists():
        raise RuntimeError("Test already evaluated. Preserve the frozen run; use a new artifact directory for a new study.")
    train_baseline()
    train_neural()
    files = [ROOT / "data" / "processed" / f"{x}.csv" for x in ["train", "validation", "test"]]
    save_json(OUT / "metrics" / "selection_frozen.json", {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "split_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, "protocol": "Train-only fitting; validation macro F1 selection; no train+validation refit; test opened only in evaluate().", "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "device": "cpu", "threads": 4, "seed": 42, "neural": json.loads((OUT / "metrics" / "neural_selected.json").read_text())})


def evaluate():
    seed_all()
    frozen = json.loads((OUT / "metrics" / "selection_frozen.json").read_text())
    if (OUT / "metrics" / "test_results.json").exists():
        raise RuntimeError("Held-out evaluation already recorded")
    for name, digest in frozen["split_sha256"].items():
        assert hashlib.sha256((ROOT / "data" / "processed" / name).read_bytes()).hexdigest() == digest
    test = read_split("test")
    sets = [set(read_split(n).sentence) for n in ["train", "validation", "test"]]
    assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
    y = np.array([LABELS.index(x) for x in test.label])
    baseline = joblib.load(OUT / "models" / "baseline.joblib")
    neural_name = frozen["neural"]["name"]
    path = OUT / "models" / neural_name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    dataset = encoded(tokenizer, test)
    results = {}
    results["majority"] = metrics(y, np.full(len(y), 1))
    predictions = {}
    for name in ["baseline", neural_name]:
        start = time.perf_counter()
        if name == "baseline":
            probs = baseline.predict_proba(test.sentence)[:, [list(baseline.classes_).index(x) for x in LABELS]]
            files = [OUT / "models" / "baseline.joblib"]
        else:
            probs, _ = probabilities(model, dataset)
            files = list(path.glob("*"))
        elapsed = time.perf_counter()-start
        pred = probs.argmax(1)
        predictions[name] = pred
        results[name] = metrics(y, pred)
        results[name].update({"inference_seconds": elapsed, "milliseconds_per_sentence_batched": elapsed/len(y)*1000, "artifact_bytes": sum(f.stat().st_size for f in files if f.is_file())})
        frame = test.copy()
        frame["predicted"] = [LABELS[i] for i in pred]
        frame["confidence"] = probs.max(1)
        frame["correct"] = pred == y
        frame["word_count"] = frame.sentence.str.split().str.len()
        frame.to_csv(OUT / "predictions" / f"{name}_test.csv", index=False)
        results[name]["length_slices"] = {k: {"n": int(mask.sum()), "accuracy": float((pred[mask] == y[mask]).mean())} for k, mask in {"up_to_25_words": frame.word_count.to_numpy() <= 25, "over_25_words": frame.word_count.to_numpy() > 25}.items()}
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        differences.append(metrics(y[idx], predictions[neural_name][idx])["macro_f1"] - metrics(y[idx], predictions["baseline"][idx])["macro_f1"])
    results["paired_bootstrap"] = {"replicates": 2000, "seed": 42, "neural_minus_baseline_macro_f1_ci95": np.quantile(differences, [.025,.975]).tolist(), "interpretation": "Conditional on this random sentence split and fitted models; not an entity/time generalization interval."}
    save_json(OUT / "metrics" / "test_results.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "evaluate"])
    args = parser.parse_args()
    select() if args.stage == "select" else evaluate()
