# Model provenance and use

The selected checkpoints are included for the OutSentimented educational
sentiment demonstration. Other trials and upstream downloads remain local.

- `artifacts/models/baseline.joblib`: TF-IDF and logistic regression fitted on
  the project's training partition.
- `artifacts/models/bert_lr1e-4/`: fine-tuned from
  [prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny), upstream
  revision recorded in `artifacts/metrics/pretrained_provenance.json`.
- Training data: Malo et al., [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank),
  `sentences_75agree`, CC BY-NC-SA 3.0. Dataset checksum and partition details
  are documented in README.md and the final report.

The repository's MIT license covers original code and documents; it does not
relicense the dataset or override third-party terms. This project makes no
claim that trained weights are exempt from dataset restrictions. Review the
applicable upstream and dataset terms before redistribution or commercial use.

Predictions and confidence scores are for educational use and require human
review. Only load trusted checkpoints; joblib files can execute code when loaded.
