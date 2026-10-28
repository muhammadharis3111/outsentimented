# OutSentimented Project Handoff

This handoff records the verified Week 8 state and the safest path to continue the project. Milestone 1 is complete. The next work should begin with the Week 12 baseline and local TensorFlow environment validation; no trained-model result currently exists.

## Current Project State

- Local repository: `/Users/retailo/Documents/Haris/7th Semester/ADL/Labs/Project`
- GitHub repository: https://github.com/muhammadharis3111/outsentimented
- Branch: `main`
- Remote visibility: public
- Remote Week 8 HEAD before this local handoff: `9f28d1b`
- Repository license: MIT
- Dataset license: CC BY-NC-SA 3.0
- Python target: 3.10

The remote Week 8 history contains four commits, all authored and committed as:

```text
Muhammad Haris <233908006+muhammadharis3111@users.noreply.github.com>
```

Repository-local Git identity is configured in `.git/config`. Do not change the global Git identity.

## Completed Week 8 Work

- Four-page IEEE proposal in DOCX and PDF
- Executed Financial PhraseBank EDA notebook
- Verified source archive checksum and configuration size
- Missing-value and exact-duplicate audit
- Deterministic stratified train, validation, and test partitions
- Class distribution, sentence-length analysis, samples, and class-level bigrams
- Typed classifier interface
- Reproducible notebook execution script
- README with setup, provenance, findings, scope, and milestone status
- MIT license, pinned direct dependencies, tests, and Git hygiene

The Week 8 package intentionally contains no trained TF-IDF model, BERT checkpoint, model weights, baseline score, or claimed test performance.

## Verified Dataset State

The notebook uses Financial PhraseBank `sentences_75agree`.

| Measure | Verified value |
| --- | ---: |
| Raw rows | 3,453 |
| Raw neutral | 2,146 |
| Raw positive | 887 |
| Raw negative | 420 |
| Exact duplicate excess | 5 |
| Unique rows after deduplication | 3,448 |
| Missing or blank values | 0 |
| Conflicting duplicate labels | 0 |

The expected archive SHA-256 is:

```text
0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6
```

The deterministic split uses seed `42`.

| Split | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 294 | 1,498 | 621 | 2,413 |
| Validation | 63 | 321 | 133 | 517 |
| Test | 63 | 322 | 133 | 518 |

The three sentence sets have zero overlap. Raw and processed data remain ignored by Git.

## Reproduce Week 8

From the repository root:

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/run_notebook.py
.venv/bin/python -m pytest -q
```

The first notebook execution requires network access. Later executions can reuse the ignored archive in `data/raw/`.

Expected verification result:

```text
1 passed
```

All notebook code cells must execute without errors. Python files and notebook code cells must continue to contain no inline comments and no docstrings.

## Important Files

- `README.md` contains the public project overview and reproduction instructions.
- `notebooks/01_financial_phrasebank_eda.ipynb` contains the executed Week 8 analysis.
- `reports/OutSentimented_Week_8_Proposal.docx` is the editable proposal.
- `reports/OutSentimented_Week_8_Proposal.pdf` is the submission-ready proposal.
- `src/outsentimented/api.py` defines the classifier contract.
- `scripts/run_notebook.py` executes the EDA notebook from the repository root.
- `tests/test_api.py` checks the typed interface contract.

## Week 12 Continuation Plan

### Validate the Training Environment

Create a separate Python 3.10 environment for TensorFlow and KerasHub so the verified EDA environment remains stable. Before full training, record the selected package versions and confirm:

1. TensorFlow imports successfully.
2. The Metal device is visible on the M1 MacBook Pro.
3. A small tensor operation succeeds.
4. One short optimization step completes without an out-of-memory or device error.
5. The same smoke test can run on CPU as a slower fallback.

Do not add TensorFlow packages to `requirements.txt` until a compatible combination has been validated locally.

### Implement the Baseline First

Add a reusable TF-IDF and multinomial logistic-regression pipeline outside the notebook. Fit vocabulary and estimator state only on the training split. Use validation macro F1 for model selection.

Planned comparisons:

- Unigrams versus unigrams and bigrams
- Minimum document frequency
- Maximum feature count
- Logistic-regression regularization strength
- Unweighted versus balanced class weighting

Save experiment settings and validation results in a machine-readable format. Do not inspect or optimize against test predictions during baseline selection.

Suggested implementation areas:

```text
src/outsentimented/baseline.py
scripts/train_baseline.py
tests/test_baseline.py
artifacts/metrics/
```

Add generated model files and large experiment artifacts to `.gitignore` before training.

### Prepare the BERT Pipeline

After the baseline is fixed, implement the planned KerasHub `bert_base_en_uncased` classifier with three output classes and a maximum sequence length of 128. Start with a small batch size and a short run. Record learning rate, epoch limit, dropout decisions, best epoch, validation metrics, training duration, hardware, and package versions.

Use early stopping and restore the best validation checkpoint. Keep the test split untouched until the baseline and BERT configurations are frozen.

### Evaluate Only After Model Selection

The final comparison must report:

- Accuracy
- Macro precision
- Macro recall
- Macro F1
- Per-class precision, recall, and F1
- Confusion matrix with raw and normalized counts
- Reviewed false negatives, false positives, and neutral confusions
- Training time, inference latency, and model size as secondary measures

Macro F1 remains the primary selection metric because the minority negative class must remain visible.

## Scope and Safety Boundaries

- The classifier supports analyst triage and is not investment advice.
- Input is one English financial sentence.
- Output is one sentiment label and a confidence score.
- Live feeds, portfolio actions, price forecasting, article summarization, and authentication are outside the current module scope.
- Do not publish or relicense the source dataset under MIT.
- Do not commit raw data, processed split CSV files, model weights, virtual environments, caches, or render intermediates.
- Do not claim baseline or BERT performance until the corresponding experiment has run and been verified.

## Git Workflow

Before every future commit, verify:

```bash
git config --show-origin --get user.name
git config --show-origin --get user.email
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
git status --short
```

Expected identity:

```text
Muhammad Haris
233908006+muhammadharis3111@users.noreply.github.com
```

Use separate logical commits for the training environment, baseline implementation, baseline results, BERT implementation, and evaluated results. Review generated files before staging and push only after tests and notebook execution pass.

## Recommended Next Action

Start a new branch from `main`, validate the TensorFlow and Metal environment, and commit only the documented compatibility result and environment files. Then implement the TF-IDF baseline without touching the held-out test set.
