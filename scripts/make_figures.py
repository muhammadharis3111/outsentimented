import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / os.environ.get("OUTSENTIMENTED_ARTIFACTS", "artifacts")
results = json.loads((out / "metrics/test_results.json").read_text())
name = json.loads((out / "metrics/neural_selected.json").read_text())["name"]
labels = ["Negative", "Neutral", "Positive"]
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
fig, ax = plt.subplots(figsize=(3.5,2.5))
ax.bar(["Negative","Neutral","Positive"],[420,2141,887],color=["#A44A4A","#657383","#168579"])
ax.set(ylabel="Unique sentences",title="Corpus after deduplication")
fig.tight_layout()
fig.savefig(out / "figures/class_distribution.png")
plt.close(fig)
trials = json.loads((out / "metrics/neural_trials.json").read_text())
base = json.loads((out / "metrics/baseline_selected.json").read_text())
fig, ax = plt.subplots(figsize=(3.5,2.8))
ax.barh(["TF-IDF + LR","BERT 2e-5","BERT 1e-4","Frozen 1e-3"],[base["validation_macro_f1"]]+[t["validation_macro_f1"] for t in trials],color=["#55759A","#168579","#168579","#657383"])
ax.set(xlim=(0,1),xlabel="Best validation macro F1")
fig.tight_layout()
fig.savefig(out / "figures/validation_comparison.png")
plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
for history_path in sorted((out / "metrics").glob("*_history.json")):
    h = json.loads(history_path.read_text())
    tag = history_path.stem.removesuffix("_history")
    x = [r["epoch"] for r in h]
    axes[0].plot(x, [r["train_loss"] for r in h], label=tag+" train")
    axes[0].plot(x, [r["validation_loss"] for r in h], linestyle="--", label=tag+" val")
    axes[1].plot(x, [r["train_accuracy"] for r in h], label=tag+" train")
    axes[1].plot(x, [r["validation_accuracy"] for r in h], linestyle="--", label=tag+" val")
    axes[2].plot(x, [r["validation_macro_f1"] for r in h], label=tag)
for ax, title in zip(axes, ["Cross-entropy loss", "Accuracy", "Validation macro F1"]):
    ax.set(xlabel="Epoch", title=title)
    ax.grid(alpha=.2)
axes[0].legend(fontsize=6)
axes[2].legend(fontsize=6)
fig.tight_layout()
fig.savefig(out / "figures/learning_curves.png")
plt.close(fig)
h = json.loads((out / "metrics" / f"{name}_history.json").read_text())
fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.1))
for ax, metric in zip(axes, ["loss", "accuracy"]):
    for split, linestyle in [("train", "-"), ("validation", "--")]:
        ax.plot([r["epoch"] for r in h], [r[f"{split}_{metric}"] for r in h], linestyle=linestyle, label=split)
    ax.set(xlabel="Epoch", ylabel=metric.capitalize())
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "figures/selected_curves.png")
plt.close(fig)
for model in ["baseline", name]:
    cm = np.array(results[model]["confusion_matrix"])
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, matrix, title in zip(axes, [cm, cm/cm.sum(1,keepdims=True)], ["Counts", "Row normalized"]):
        ax.imshow(matrix, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f"{matrix[i,j]:.2f}" if matrix.dtype.kind=="f" else str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j]>matrix.max()/2 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels, xlabel="Predicted", ylabel="True", title=title)
    fig.tight_layout()
    fig.savefig(out / f"figures/{model}_confusion.png")
    plt.close(fig)
names = ["majority", "baseline", name]
fig, ax = plt.subplots(figsize=(6, 3.3))
x = np.arange(3)
ax.bar(x-.18, [results[k]["accuracy"] for k in names], .36, label="Accuracy", color="#526C9D")
ax.bar(x+.18, [results[k]["macro_f1"] for k in names], .36, label="Macro F1", color="#168579")
ax.set(xticks=x, xticklabels=["Majority", "TF-IDF + LR", "BERT-tiny"], ylim=(0,1), ylabel="Held-out score")
ax.legend()
fig.tight_layout()
fig.savefig(out / "figures/test_comparison.png")
