from pathlib import Path
import sys
import argparse

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path)
args = parser.parse_args()
path = root / "notebooks" / "01_financial_phrasebank_eda.ipynb"
notebook = nbformat.read(path, as_version=4)
km = KernelManager(kernel_name="python3")
km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
client = NotebookClient(
    notebook,
    km=km,
    timeout=180,
    kernel_name="python3",
    resources={"metadata": {"path": str(root)}},
    allow_errors=False,
)
client.execute()
nbformat.write(notebook, args.output or path)

