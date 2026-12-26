import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / "notebooks/02_final_experiments.ipynb"
notebook = nbformat.read(path, as_version=4)
km = KernelManager(kernel_name="python3")
km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
client = NotebookClient(notebook, km=km, timeout=7200, resources={"metadata": {"path": str(root)}}, allow_errors=False)
client.execute()
assert all(c.execution_count is not None for c in notebook.cells if c.cell_type == "code")
nbformat.write(notebook, path)
print("Executed", path)
