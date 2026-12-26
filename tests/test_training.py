import json

import numpy as np
import pytest

from outsentimented.experiment import LABELS, OUT, metrics, read_split
from outsentimented.inference import Classifier


def test_partitions_and_supports():
    frames = [read_split(n) for n in ["train", "validation", "test"]]
    assert [len(f) for f in frames] == [2413, 517, 518]
    sets = [set(f.sentence) for f in frames]
    assert len(set.union(*sets)) == 3448
    assert not any(sets[i] & sets[j] for i in range(3) for j in range(i))


def test_metrics_keep_missing_class():
    result = metrics(np.array([0, 1, 2]), np.array([1, 1, 1]))
    assert result["accuracy"] == pytest.approx(1/3)
    assert result["macro_f1"] == pytest.approx(1/6)
    assert result["confusion_matrix"] == [[0, 1, 0]] * 3


def test_saved_models_and_input_contract():
    name = json.loads((OUT / "metrics" / "neural_selected.json").read_text())["name"]
    for path, is_baseline in [(OUT / "models" / "baseline.joblib", True), (OUT / "models" / name, False)]:
        classifier = Classifier(path, is_baseline)
        output = classifier("The company reported a rise in operating profit.")
        assert output["label"] in LABELS
        assert 0 <= output["confidence"] <= 1
        with pytest.raises(ValueError):
            classifier("  ")


def test_test_metrics_match_saved_predictions():
    import pandas as pd
    results = json.loads((OUT / "metrics" / "test_results.json").read_text())
    for path in (OUT / "predictions").glob("*_test.csv"):
        frame = pd.read_csv(path)
        score = metrics([LABELS.index(x) for x in frame.label], [LABELS.index(x) for x in frame.predicted])
        assert score["macro_f1"] == pytest.approx(results[path.stem.removesuffix("_test")]["macro_f1"])
