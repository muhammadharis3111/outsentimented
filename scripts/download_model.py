import json
import os
from pathlib import Path
from urllib.request import urlretrieve

root = Path(__file__).resolve().parents[1]
target = root / os.environ.get("OUTSENTIMENTED_ARTIFACTS", "artifacts") / "pretrained"
target.mkdir(parents=True, exist_ok=True)
repo = "prajjwal1/bert-tiny"
record = target / "provenance.json"
if record.exists():
    revision = json.loads(record.read_text())["revision"]
else:
    revision = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
for name in ["config.json", "vocab.txt", "pytorch_model.bin"]:
    path = target / name
    if not path.exists():
        urlretrieve(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", path)
record.write_text(json.dumps({"repo": repo, "revision": revision, "license": "MIT", "url": f"https://huggingface.co/{repo}"}, indent=2))
print(record.read_text())
