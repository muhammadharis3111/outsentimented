from pathlib import Path

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from outsentimented.api import SentimentPrediction


class Classifier:
    def __init__(self, path: str | Path, baseline: bool = False):
        self.baseline = baseline
        if baseline:
            self.model = joblib.load(path)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()

    def __call__(self, sentence: str) -> SentimentPrediction:
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError("Enter a nonempty English financial sentence")
        if self.baseline:
            probs = self.model.predict_proba([sentence])[0]
            index = int(probs.argmax())
            return {"label": str(self.model.classes_[index]), "confidence": float(probs[index])}
        inputs = self.tokenizer(sentence, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            probs = self.model(**inputs).logits.softmax(-1)[0]
        index = int(probs.argmax())
        return {"label": self.model.config.id2label[index], "confidence": float(probs[index])}
