import ast
import hashlib
import io
import json
import subprocess
import sys
import tokenize
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import nbformat

root = Path(__file__).resolve().parents[1]
out = root / "artifacts"
notebook = nbformat.read(root / "notebooks/02_final_experiments.ipynb", 4)
eda = nbformat.read(out / "build/verified_eda.ipynb", 4)
assert all(c.execution_count is not None for c in eda.cells if c.cell_type == "code")
assert not any(o.output_type == "error" for c in eda.cells for o in c.get("outputs", []))
original_paths = ["notebooks/01_financial_phrasebank_eda.ipynb", "reports/OutSentimented_Week_8_Proposal.pdf", "reports/OutSentimented_Week_8_Proposal.docx"]
for name in original_paths:
    original = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=root)
    assert original == (root / name).read_bytes(), name
manifest = json.loads((out / "metrics/selection_frozen.json").read_text())
for name, digest in manifest["split_sha256"].items():
    assert hashlib.sha256((root / "data/processed" / name).read_bytes()).hexdigest() == digest
cells = [c for c in notebook.cells if c.cell_type == "code"]
assert all(c.execution_count is not None for c in cells)
assert not any(o.output_type == "error" for c in cells for o in c.get("outputs", []))
sources = [(str(p.relative_to(root)), p.read_text()) for d in ["src", "scripts", "tests"] for p in (root / d).rglob("*.py")]
sources.extend((f"notebook_cell_{i}", c.source) for i,c in enumerate(cells))
for name, source in sources:
    tree = ast.parse(source)
    assert not any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(source).readline)), name
    assert all(ast.get_docstring(n) is None for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))), name
pdf = root / "reports/OutSentimented_Final_Report.pdf"
info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
pages = int(next(line.split(":")[1] for line in info.splitlines() if line.startswith("Pages:")))
assert pages == 6
pptx = root / "reports/OutSentimented_Defense.pptx"
ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
with ZipFile(pptx) as z:
    notes = [n for n in z.namelist() if n.startswith("ppt/notesSlides/notesSlide") and n.endswith(".xml")]
    assert len(notes) == 12
    for name in notes:
        texts = " ".join(ET.fromstring(z.read(name)).itertext())
        assert "Notes" in texts and "Sources" in texts
    assert len([n for n in z.namelist() if n.endswith(".xlsx")]) == 5
receipt = json.loads((out / "build/slides/validation.json").read_text())
assert receipt["presentationLayout"]["finding_count"] == 0
assert receipt["packageIntegrity"]["status"] == "pass"
assert receipt["finalSha256"] == hashlib.sha256(pptx.read_bytes()).hexdigest()
test_run = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=root, text=True, capture_output=True, check=True)
files = [pdf, pptx, root / "notebooks/02_final_experiments.ipynb"] + list((out / "models").rglob("*.safetensors")) + [out / "models/baseline.joblib"]
provenance = json.loads((out / "pretrained/provenance.json").read_text())
provenance["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / "pretrained").iterdir() if p.name != "provenance.json"}
(out / "metrics/pretrained_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
report = {"verified_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(), "tests":test_run.stdout.strip(), "notebook_executed_code_cells":len(cells), "notebook_errors":0, "report_pages":pages, "slides":12, "native_chart_workbooks":5, "speaker_notes_verified":True, "code_comments_and_docstrings":0, "visual_review":"All six final report pages and twelve authored slide renders inspected; no clipping or overlap observed. PowerPoint desktop execution was not tested.", "test_protocol":"One held-out evaluation after timestamped validation selection. No post-test parameter tuning.", "model_scope_change":"BERT-tiny / PyTorch / CPU replaces proposed BERT-base / KerasHub. BERT-base untrained.", "file_sha256": {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, "published":False, "lms_submitted":False}
(out / "metrics/verification.json").write_text(json.dumps(report,indent=2)+"\n")
report["eda_reexecuted_without_errors"] = True
report["original_artifacts_byte_preserved"] = original_paths
(out / "metrics/verification.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
