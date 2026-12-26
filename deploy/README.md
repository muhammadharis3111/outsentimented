# Streamlit deployment

This interface uses the same saved classifiers as the offline browser app.
No model training, model download, external API, or secret is needed at runtime.

## Local

From the repository root, using the existing Python 3.10 training environment:

```bash
uv pip install --python .venv-train/bin/python -r deploy/requirements.txt
.venv-train/bin/python -m streamlit run deploy/streamlit_app.py
```

For a fresh environment, Python 3.11 is also a deployment target. Install
`deploy/requirements.txt` directly; do not install the training project package,
whose Python constraint preserves the original Python 3.10 experiment setup.

## Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using the GitHub account with admin
   access to `muhammadharis3111/outsentimented`.
2. Choose Create app / Deploy a public app from GitHub.
3. Repository: `muhammadharis3111/outsentimented`.
4. Branch: `main`.
5. Main file path: `deploy/streamlit_app.py`.
6. In Advanced settings select Python **3.11**; leave Secrets empty.
7. Deploy, wait for dependency installation, and test a sample sentence.

Community Cloud selects the dependency file beside the entry point, so
`deploy/requirements.txt` takes precedence over the root training files.
Linux uses CPU-only PyTorch. Model instances are cached across reruns and
inference is serialized by the shared service lock. Results are held in
the current user's session and cleared when the input changes.

Required files include the selected BERT folder, baseline.joblib,
artifacts/metrics/neural_selected.json, artifacts/metrics/test_results.json,
src/outsentimented/, deploy/, and .streamlit/config.toml. Selected weights are
tracked explicitly even though unused model directories remain ignored.

The original Python HTTP app remains available at port 8000 for offline demos.
See MODEL_NOTICE.md for provenance and licensing context.

Docs: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
