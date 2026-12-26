import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from outsentimented.experiment import OUT
from outsentimented.inference import Classifier

parser = argparse.ArgumentParser(description="Local financial sentence classifier. Confidence is uncalibrated; analyst triage only.")
parser.add_argument("sentence")
parser.add_argument("--baseline", action="store_true")
args = parser.parse_args()
name = json.loads((OUT / "metrics" / "neural_selected.json").read_text())["name"]
path = OUT / "models" / ("baseline.joblib" if args.baseline else name)
print(json.dumps(Classifier(path, args.baseline)(args.sentence), indent=2))
