# OutSentimented

MGT488 Advanced Deep Learning: financial sentence sentiment using TF-IDF logistic regression and a fine-tuned pretrained compact BERT. Muhammad Haris (FA23-BBD-094) and Sobia Rauf (FA23-BBD-133).

Milestones 2-4 are complete. Original proposal/EDA files are preserved. A Streamlit deployment entry point is included; LMS submission is separate.

## Deliverables

- [Six-page IEEE-style final report](reports/OutSentimented_Final_Report.pdf)
- [Twelve-slide editable defense deck with notes](reports/OutSentimented_Defense.pptx)
- [Executed final notebook](notebooks/02_final_experiments.ipynb)
- [Executed Week 8 EDA](notebooks/01_financial_phrasebank_eda.ipynb)
- [Original proposal](reports/OutSentimented_Week_8_Proposal.pdf)
- [Report text source](reports/OutSentimented_Final_Report_Source.md); `scripts/build_report.py` supplies layout, figures and tables.

## Actual results

| Model | Validation macro F1 | Test accuracy | Test macro F1 | Test negative recall |
| --- | ---: | ---: | ---: | ---: |
| Majority neutral | — | 0.6216 | 0.2556 | 0.0000 |
| TF-IDF + logistic regression | 0.8114 | 0.8494 | 0.8013 | 0.6508 |
| Fine-tuned BERT-tiny | 0.7674 | 0.8359 | 0.7623 | 0.5079 |

All scores are measured on the same 518 held-out sentences after validation-only selection, without train+validation refitting. The paired 2,000-resample 95% bootstrap interval for neural minus baseline macro F1 is [-0.0868, 0.0039]. The baseline leads on this split; the interval includes zero and does not establish a general ranking.

**Scope change:** the proposal named KerasHub BERT-base. Actual experiments use PyTorch 2.5.1 and `prajjwal1/bert-tiny` (2 encoder layers, width 128, 2 heads, 4,386,307 parameters). TensorFlow 2.21.0 imported but exposed CPU only; PyTorch reported MPS unavailable in this execution environment. CPU training completed all trials. BERT-base remains untrained. This change and its limits are disclosed in the report and notebook.

## Quick start and demo

### Streamlit web deployment

The Streamlit interface is `deploy/streamlit_app.py` and uses the same saved
BERT-tiny and baseline models as the offline demo. See
[deployment instructions](deploy/README.md) for local startup and Streamlit
Community Cloud settings. Use branch `main`, entry point
`deploy/streamlit_app.py`, and Python 3.11 on Community Cloud. Selected model
artifacts are included; unused checkpoints, datasets, environments, and raw
predictions remain ignored. See [model provenance](MODEL_NOTICE.md).

### Web app for the lab final

On this Mac, double-click **Start OutSentimented.command** in the project folder. It loads the saved models and opens the app in your default browser. Keep the terminal window open while presenting; press **Ctrl+C** in that window to stop it.

Or run from this directory:

```bash
.venv-train/bin/python scripts/web_app.py --open
```

Open **http://127.0.0.1:8000** if the browser does not open automatically. If port 8000 is occupied, add `--port 8001` and use the address printed in the terminal. The app binds to this computer only.

Enter an English financial sentence (up to 2,000 characters), or click a sample headline, then **Analyze sentiment**. The app shows real BERT-tiny and TF-IDF/logistic-regression predictions side by side, confidence scores, and whether the models agree. **Cmd+Enter** / **Ctrl+Enter** also starts analysis. Editing or clearing the input removes previous results to prevent confusing an old prediction with new text.

All inference, fonts and assets work offline using the existing `.venv-train` and `artifacts/models/`; no extra package installation, API key or model download is needed on this machine. Models load once at startup. Confidence is uncalibrated, and BERT truncates to 128 tokens. The interface includes measured held-out results and limitations under **About the models & measured results**. This is a local demonstration app, not a public hosting setup.

For the lab final: open `reports/OutSentimented_Defense.pptx` (12 slides), start this app, and demonstrate a few sentences. The report and backend code do not need to be submitted under the supplied lab instructions.

### Command-line demo and validation

The completed local training environment is `.venv-train`. From this directory:

```bash
.venv-train/bin/python scripts/demo.py 'Operating profit increased from the previous year.'
.venv-train/bin/python scripts/demo.py --baseline 'Operating profit increased from the previous year.'
.venv-train/bin/python -m pytest -q
.venv-train/bin/python scripts/run_final_notebook.py
```

The CLI loads local weights offline. It accepts a nonblank sentence and returns `label` and `confidence`, matching the typed classifier contract. Confidence is uncalibrated. Intended use is analyst triage, not investment advice or price prediction.

For a new environment on the recorded Python 3.10/macOS platform:

```bash
uv venv --python 3.10 .venv-train
uv pip install --python .venv-train/bin/python -r requirements-lock.txt
```

`requirements-train.txt` lists direct dependencies; `requirements-lock.txt` records all resolved versions. The original `.venv` is preserved separately. Jupyter execution requires localhost socket permission.

Report rebuilding uses `scripts/build_report.py`. Slide authoring uses the bundled Artifact Tool and presentation helpers at the paths recorded in `scripts/build_slides.mjs`; viewing or editing the final PPTX does not require that authoring runtime. To verify the EDA without replacing its original executed notebook, pass `--output artifacts/build/verified_eda.ipynb` to `scripts/run_notebook.py`.

## Reproduce the experiments

Use a new artifact directory to preserve the delivered results:

```bash
.venv-train/bin/python scripts/run_notebook.py
export OUTSENTIMENTED_ARTIFACTS=artifacts/reproduction
.venv-train/bin/python scripts/download_model.py
PYTHONPATH=src .venv-train/bin/python -m outsentimented.experiment select
PYTHONPATH=src .venv-train/bin/python -m outsentimented.experiment evaluate
.venv-train/bin/python scripts/make_figures.py
unset OUTSENTIMENTED_ARTIFACTS
```

The verified EDA creates the same split CSVs. The download script pins the upstream BERT revision. Both selection and evaluation refuse to overwrite an existing test-result file. Partition hashes are checked before evaluation. Numerical reproduction outside the recorded environment may vary slightly.

The final notebook defaults to auditing the saved run. Optional full execution uses `OUTSENTIMENTED_RETRAIN=1` and a fresh `OUTSENTIMENTED_ARTIFACTS` path. Do not regenerate notebook source unless intentionally replacing the executed notebook. A new experiment requires a new qualitative error review; the delivered interpretations describe only the delivered predictions.

## Completed experiments and saved files

Eight baseline trials compare unigram/unigram+bigram features, C=1/4 and none/balanced class weighting. Fixed settings are `min_df=2`, 20,000 maximum features, sublinear TF and 1,500 iterations. Winner: unigrams, C=4, balanced.

Two full BERT trials use learning rates 2e-5 and 1e-4; a frozen-encoder ablation uses 1e-3. All use seed 42, batch 32, sequence length 128, AdamW, weight decay 0.01, 10% warmup, linear decay, gradient clipping 1.0, dropout 0.1, maximum eight epochs and patience two. The ablation also changes learning rate and is not a causal estimate of freezing alone.

Best neural validation F1: 0.4413 at epoch 7 for 2e-5; 0.7674 at epoch 8 for 1e-4; 0.3935 at epoch 6 frozen. Neural training totals 271 seconds; the baseline grid takes 1.44 seconds, excluding imports/downloads.

| Location | Contents |
| --- | --- |
| `artifacts/metrics/` | All trials, histories, selected configs, frozen manifest, full test/per-class metrics, bootstrap interval, error review and verification |
| `artifacts/figures/` | Actual loss/accuracy/F1 curves, comparisons, raw and normalized confusion matrices |
| `artifacts/models/baseline.joblib` | Fitted vocabulary and logistic regression |
| `artifacts/models/bert_lr1e-4/` | Selected fine-tuned safetensors, tokenizer and config; other trial checkpoints are also retained |
| `artifacts/predictions/` | Local held-out predictions with source text; ignored by Git |
| `artifacts/pretrained/` | Pinned upstream weights/provenance; ignored by Git |

Batched test inference averaged 0.020 ms/sentence for LR and 1.499 for BERT, excluding loading and BERT tokenization. Saved artifacts occupy 0.18 MB and 18.50 MB. These are one local measurement, not production latency estimates. Trained weights are supplied locally; no hosted weight URL is claimed.

## Dataset and limitations

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank), `sentences_75agree`, has 3,453 raw rows. Removing five neutral exact duplicates leaves 3,448 distinct sentences. No missing/blank fields or conflicting duplicate labels were found. Source archive SHA-256: `0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6`.

| Split | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 294 | 1,498 | 621 | 2,413 |
| Validation | 63 | 321 | 133 | 517 |
| Test | 63 | 322 | 133 | 518 |

Exact sentence overlap is zero. Near duplicates and issuer/event overlap are not ruled out. One seed, one random sentence split, historical English data, limited model search and uncalibrated confidence constrain conclusions. No live business savings, temporal generalization or demographic fairness is claimed. BERT-base and domain-specific encoders are untested.

Dataset license: CC BY-NC-SA 3.0. Original code/documents: MIT. The code license does not relicense the data. Raw/processed data, predictions, unused weights, environments and caches are ignored by Git. Selected deployment weights are included with provenance in MODEL_NOTICE.md; review applicable restrictions before redistribution or commercial use.

## Validation and milestone mapping

Five functional tests pass: interface contract, partition integrity, macro averaging with an unpredicted class, model reload/input handling, and metric recomputation from predictions. The final notebook executes every code cell without error. Artifact and visual checks are recorded in `artifacts/metrics/verification.json`.

| Milestone | Delivered evidence |
| --- | --- |
| 1 | Preserved proposal and executed EDA |
| 2 | Working baseline, preprocessing and actual loss/accuracy curves |
| 3 | Trained compact transformer, validation tuning/ablation, saved checkpoints and held-out benchmarks |
| 4 | IEEE-style report, defense deck, executed notebook and offline demo |

The final experiments and Streamlit deployment are prepared on `final-local-experiments` for integration into `main`; no LMS submission is performed by this repository workflow. AI assistance generated implementation/documentation and ran the recorded experiments. Team members must review the work, understand the methods, rehearse the defense and follow institutional disclosure rules. No human contribution history is invented.

## References

1. Malo et al., [Good Debt or Bad Debt](https://arxiv.org/abs/1307.5336), JASIST, 2014.
2. Devlin et al., [BERT](https://aclanthology.org/N19-1423/), NAACL-HLT, 2019.
3. Turc et al., [Well-Read Students Learn Better](https://arxiv.org/abs/1908.08962), 2019.
4. Bhargava et al., [Generalization in NLI](https://arxiv.org/abs/2110.01518), 2021.
5. [BERT-tiny model card](https://huggingface.co/prajjwal1/bert-tiny), revision `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837`, MIT.
6. Pedregosa et al., Scikit-learn, JMLR, 2011; Paszke et al., PyTorch, NeurIPS, 2019; Wolf et al., Transformers, EMNLP System Demonstrations, 2020. All package versions are recorded in the dependency lock.
