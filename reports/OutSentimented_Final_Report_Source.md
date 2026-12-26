OutSentimented: Reproducible Financial Sentiment<br/>Classification with TF-IDF and Compact BERT

Muhammad Haris (FA23-BBD-094) and Sobia Rauf (FA23-BBD-133)<br/>BS Business Data Analytics, Department of Management Sciences<br/>MGT488 Advanced Deep Learning - Final Technical Report

<b>Abstract - </b>Financial sentiment classification can support an analyst's first-pass review of news, but architectural complexity alone does not establish utility. This project compares a train-only TF-IDF logistic-regression pipeline with a fine-tuned compact pretrained BERT on Financial PhraseBank at 75% annotator agreement. Exact deduplication leaves 3,448 sentences, partitioned into 2,413 training, 517 validation and 518 held-out test sentences. Eight lexical trials, two neural learning-rate trials and one frozen-encoder ablation use validation macro F1. Choices are recorded before test evaluation. The selected lexical model obtains test accuracy 0.8494 and macro F1 0.8013; the selected BERT-tiny obtains 0.8359 and 0.7623, respectively. Saved checkpoints, complete histories, an executed notebook and a local demo make the comparison inspectable. The study uses one seed and one random sentence split; it does not establish out-of-time performance, calibrated confidence or realized business savings.

<b>Index Terms - </b>financial sentiment, BERT, transfer learning, TF-IDF, reproducibility, analyst triage.

I. INTRODUCTION

Financial news creates a repeated interpretation task: an analyst must decide whether a sentence describes a favorable, unfavorable or neutral development for the firm concerned. A sentence about declining costs may be favorable even though the direction word is negative. A report of higher revenue may be less informative than a forecast downgrade. A useful classifier must therefore learn the relation between language and financial context rather than rely on a generic positive-word count.

OutSentimented addresses a deliberately narrow version of that problem. Its input is one English financial sentence. Its output is one of three labels and a confidence score. The intended workflow is triage: organize a queue and let a person review ambiguous or consequential items. The system does not infer future returns, recommend positions, summarize complete articles or execute trades. These boundaries keep the task aligned with the available sentence-level supervision.

The research question is whether a small contextual transformer improves over a conventional lexical model under the same fixed data partitions. A second question concerns computational cost: if the neural model is slower or less accurate, its use must be justified by evidence rather than by the appeal of the architecture. We therefore include a majority-class reference, validation-only selection, class-level evaluation and resource measurements.

II. BACKGROUND AND CONTRIBUTIONS

Malo et al. introduce the finance phrase-bank and discuss the difficulty of assigning sentiment using isolated lexical polarity [1]. BERT learns bidirectional representations that can be adapted to downstream classification [2]. Compact pretrained variants make this approach accessible at smaller computational budgets [3]. The specific public checkpoint used here is attributed to its model card and associated conversion work [4], [5]. These sources motivate the comparison; their published benchmark scores are not treated as this project's results.

The project's contribution is an auditable local experiment rather than a new pretraining method. It connects a verified archive and preserved EDA to modular training, a separately gated test stage and an offline callable classifier. Full validation histories are retained, including unsuccessful settings. The final artifacts expose failure modes and limitations alongside aggregate metrics. This evidence supports a defensible course project without claiming a universal ranking between linear models and transformers.

The business decision is whether this level of evidence justifies a prospective analyst pilot. A score above a majority baseline establishes that the system learns more than class prevalence, but it does not establish the value of a review queue. That value depends on the cost of missed adverse news, the burden of false alerts and the frequency of unfamiliar language. We measure the technical quantities available in the corpus and leave those unobserved business quantities unclaimed.

Three design choices follow from this decision. First, a conventional supervised model supplies a credible alternative with lower storage and inference costs. Second, equal class weighting in the selection metric prevents neutral accuracy from dominating the development objective. Third, error examples retain their annotated labels, even where financial interpretation is debatable. Relabeling an inconvenient held-out example after inspection would make the final score less interpretable. A future annotation study should instead define its own adjudication process and evaluation population.

III. DATA AND PREPROCESSING

Financial PhraseBank supplies short financial-news statements with sentiment annotations [1], [6]. We use only the 75% agreement configuration. The existing EDA downloads the original archive, verifies its SHA-256 against the recorded digest and checks the expected configuration size. There are 3,453 raw rows: 420 negative, 2,146 neutral and 887 positive. The audit identifies no missing or blank fields and no exact duplicate sentence with conflicting labels.

Five duplicate excess rows are removed, all neutral. The resulting 3,448 distinct strings contain 420 negative, 2,141 neutral and 887 positive sentences. Neutral accounts for approximately 62% of this corpus. Accuracy can therefore reward a classifier that largely ignores minority classes. Macro F1 is used for selection because it averages the three per-class F1 values with equal weight.

TABLE I. FIXED STRATIFIED PARTITIONS

The Week 8 splitting procedure is preserved. It first separates 15% for test with seed 42 and label stratification, then takes 517 validation records from the remainder with the same seed. Pairwise exact-sentence intersections are empty. Partition CSV digests are stored in the frozen selection manifest and checked before test evaluation. This protects the experiment against accidental data replacement between selection and reporting.

No stemming, sentiment lexicon replacement or label-dependent cleaning is applied. The lexical pipeline lowercases through the vectorizer and uses its standard word-token pattern. The neural pipeline uses the checkpoint's uncased WordPiece vocabulary. Padding and truncation produce 128 token positions, including special tokens. A sentence longer than that limit loses its tail. The two pipelines consequently use different representations of the same original strings, which is part of the intended model comparison.

Only training records fit the TF-IDF vocabulary, inverse-document-frequency weights and logistic-regression coefficients. Neural gradients also use only training records. Validation records select hyperparameters and checkpoints but never contribute gradients. The final models are not refit on the combined training and validation sets, so the saved checkpoints evaluated on test are exactly those selected during development.

IV. EXPERIMENTAL PROTOCOL

The evaluation unit is a sentence, and the unit of separation is an exact text string. This is not a company-grouped, event-grouped or chronological experiment. A shared company name, recurring report template or paraphrased event may appear in more than one partition. The initial EDA also inspects corpus-level descriptive statistics. These choices limit the strength of any claim that the test set represents unseen market conditions, even though test predictions are not used for tuning.

Model selection and evaluation are separate program stages. The selection stage saves the winning baseline and neural checkpoints and writes a timestamped manifest. The evaluation stage requires that manifest, verifies all partition hashes and refuses to overwrite an existing test-result file. Prediction CSVs are kept locally for error inspection. No architecture or hyperparameter modification follows the held-out inspection in this completed study.

For a class k, precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is their harmonic mean. Macro precision, recall and F1 are calculated by averaging the corresponding class metrics, not by taking the harmonic mean of the two macro averages. The label order is fixed as negative, neutral and positive, including when a model predicts none of a class. Undefined precision is assigned zero rather than silently dropping the class.

A majority-neutral classifier provides a transparent lower reference. Both selected learned models receive the same 518 held-out sentences. We also use a paired bootstrap with 2,000 seed-42 resamples to describe uncertainty in their macro-F1 difference. The same sentence indices are drawn for both models. This interval conditions on the fitted models and available split; it does not include retraining variation or distribution shift.

Fig. 1. Unique sentence counts after exact duplicate removal. Neutral remains the dominant class.

Preprocessing choices also affect interpretability. A high agreement subset reduces some ambiguity but excludes examples on which annotators disagree more often. It should not be mistaken for an unbiased sample of every financial communication. The corpus's fixed label inventory describes annotated sentence sentiment rather than the magnitude or duration of an event's financial impact. We therefore do not convert predicted classes into prices, risk scores or recommendations.

Because both models reuse the same split, their paired differences are more interpretable than scores assembled from unrelated published studies. Nevertheless, comparable data access does not imply equal model capacity or equal computational budget. We report the search space explicitly rather than describe the selected configurations as globally optimal.

V. MODEL ARCHITECTURES

The comparison baseline is a scikit-learn Pipeline consisting of TF-IDF and multinomial logistic regression [7]. Sublinear term frequency reduces the relative influence of repeated words. Terms must occur in at least two training documents, and the vocabulary is capped at 20,000 features. Regularization controls the coefficient magnitude. Balanced class weights, when enabled, give higher per-example loss weight to the minority classes using training frequencies only.

The eight baseline trials form a full grid: unigram versus unigram-and-bigram features, inverse regularization C in {1, 4}, and class weight in {none, balanced}. The maximum solver iteration count is 1,500. The selected model uses unigrams, C=4 and balanced weights. Minimum document frequency and feature cap are fixed in this completed grid; the broader Week 8 plan to vary them is not represented as an experiment that occurred.

The advanced model is pretrained BERT-tiny, a compact member of the BERT family [2]-[5]. It has two bidirectional transformer encoder layers, hidden width 128, two attention heads per layer and feed-forward width 512. Token, positional and segment embeddings feed the encoders. A pooled classification-token representation passes through dropout and a three-output classification head. Softmax produces the reported probabilities. The model contains 4,386,307 parameters after adding the task head.

The classifier head starts from a random initialization; the encoder loads the public pretrained checkpoint. All layers are updated in the two full fine-tuning trials. The exact upstream revision is 6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837. The unmodified source files remain separate from saved task checkpoints. The model card identifies the checkpoint's MIT license [5]. Dataset licensing remains independent.

This implementation changes the original proposal, which named KerasHub BERT-base. The available TensorFlow environment exposed only a CPU device, and the separate PyTorch smoke test also reported no available MPS device within this execution environment. Compact BERT was chosen to allow a complete local study. The result is a trained transformer comparison, not evidence about the untrained 110-million-parameter BERT-base proposal.

VI. OPTIMIZATION AND ABLATION

All neural runs use seed 42, batches of 32, AdamW, weight decay 0.01 and gradient-norm clipping at 1.0. Learning rate warms up for 10% of the planned updates and then decays linearly across an eight-epoch budget. Dropout follows the checkpoint configuration at 0.1. The objective is unweighted cross-entropy. The two fully adapted runs compare starting learning rates 2e-5 and 1e-4. The final partial batch is included.

After each epoch, validation macro F1 determines whether to save a checkpoint. A strict improvement larger than 1e-8 replaces the current best; ties retain the earlier checkpoint. Training stops after two non-improving epochs or eight completed epochs. The saved best checkpoint is restored for evaluation. Training accuracy is measured online with dropout active, whereas validation is computed in evaluation mode; a direct train-validation gap includes that measurement difference.

The frozen-encoder ablation disables gradients for all BERT encoder parameters and trains only the task head at learning rate 1e-3. This tests whether adapting the representation is useful under the chosen practical training settings. Since its learning rate differs from the full runs and encoder dropout remains active during training, it is not a controlled causal estimate of encoder updating alone. No random-initialization or larger-model ablation is claimed.

TABLE II. COMPLETED VALIDATION TRIALS

The selected full neural configuration is bert_lr1e-4, with best validation macro F1 0.7674 at epoch 8. The baseline's selected validation macro F1 is 0.8114. All candidate settings and epoch histories are preserved in machine-readable JSON, so unsuccessful optimization is visible alongside the selected run.

Fig. 2. Best validation scores for the selected lexical model and all three neural trials. The frozen setting is an ablation.

The learning-rate comparison shows sensitivity to optimization budget. The 2e-5 run reaches only 0.4413 validation macro F1; the 1e-4 run reaches 0.7674. The frozen-encoder maximum is 0.3935, despite training the head at a larger learning rate. These outcomes support using full adaptation within this limited experiment. They do not show that freezing is intrinsically inferior under every pooling, regularization or training-duration choice.

The selected full run reaches its best score at the final budgeted epoch. This is evidence of a budget boundary, not proof of convergence to an optimum. Extending the budget after examining test results would require a new evaluation design. The completed comparison instead preserves the originally implemented search limit and reports the remaining optimization uncertainty.

VII. HELD-OUT RESULTS

TABLE III. TEST PERFORMANCE ON 518 SENTENCES

On the fixed held-out set, TF-IDF logistic regression obtains macro F1 0.8013, compared with 0.7623 for compact BERT. Accuracy is 0.8494 and 0.8359, respectively. These are measured outcomes of the selected saved models. No claim is made that greater architectural complexity guarantees a better score or that this comparison transfers to a differently sized transformer.

Fig. 3. Held-out accuracy and macro F1; values originate in the recorded test-result file.

TABLE IV. PER-CLASS PRECISION / RECALL / F1

Per-class performance makes the operational asymmetry explicit. A negative sentence assigned neutral may be deprioritized by a review queue. Conversely, neutral sentences assigned negative increase analyst workload. The table therefore supports interpretation beyond aggregate accuracy. The negative-class denominator is only 63, so changing a few predictions materially changes its estimated recall.

Fig. 4. Selected neural run: cross-entropy and accuracy by completed epoch. Dashed lines indicate validation. The restored checkpoint is selected by macro F1.

The paired bootstrap 95% percentile interval for neural minus baseline macro F1 is [-0.0868, 0.0039]. The observed difference is -0.0390. Resampling is performed after model choices are fixed and is descriptive uncertainty analysis, not an additional tuning signal. A new random seed or issuer-grouped split could yield a different comparison.

Baseline search takes 1.44 seconds, while the three neural runs total 271.0 seconds, excluding download and initial imports. On this local CPU run, batched model inference averages 0.020 ms per sentence for the baseline and 1.499 ms for BERT. These measurements exclude loading and BERT tokenization, include batch overhead and are not request-latency service-level estimates.

The saved baseline occupies 0.18 MB, while the selected neural model directory occupies 18.50 MB using decimal units. The latter includes tokenizer and configuration files. Neither figure includes the Python environment or original pretrained source checkpoint. The baseline offers a useful speed and storage reference when deciding whether a neural deployment warrants further investment.

VIII. ERRORS AND OPERATIONAL INTERPRETATION

<i>Lexical model.</i> Of 63 negative test records, 11 are labeled neutral and 11 positive. Of 133 positive records, 29 are labeled neutral and 3 negative. The neutral row contains 4 false negative-alert assignments and 20 positive assignments. Here 'false negative-alert assignment' means an erroneous negative prediction on neutral text; it must not be confused with a missed negative-class example.

CONFUSION COUNTS: LEXICAL MODEL (ROWS TRUE, COLUMNS PREDICTED)

<i>Compact BERT.</i> Of 63 negative test records, 6 are labeled neutral and 25 positive. Of 133 positive records, 28 are labeled neutral and 3 negative. The neutral row contains 0 false negative-alert assignments and 23 positive assignments. Here 'false negative-alert assignment' means an erroneous negative prediction on neutral text; it must not be confused with a missed negative-class example.

CONFUSION COUNTS: COMPACT BERT (ROWS TRUE, COLUMNS PREDICTED)

We inspected confident mistakes after evaluation to understand the behaviors the aggregate scores hide. The following examples are selected for explanation and are not a random sample of errors. They do not establish the prevalence of an error category. Source sentences remain in ignored local prediction files; short excerpts below serve as attributed error-analysis examples from Financial PhraseBank [1], [6].

<b>TF-IDF + LR: neutral to positive.</b> The increase range will vary up to 10 % . The directional cue is insufficient to identify financial benefit. The model assigns 0.9813 confidence despite missing the annotated neutral interpretation.

<b>BERT-tiny: positive to neutral.</b> After the takeover ... second largest rental services provider ... Market-position improvement is implicit rather than an explicit earnings increase. The model misses that contextual benefit with 0.9553 confidence. The lexical model also misses this record.

<b>BERT-tiny: negative to positive.</b> However , the net sales declined ... The model reverses an explicit decline in sales, predicting positive at 0.5258 confidence. This is a direction-sensitive failure that would weaken negative-news triage.

<b>TF-IDF + LR: neutral to negative.</b> ... operating profit totaled EUR 20.5 mn . A reported level without a comparison is annotated neutral. The negative prediction at 0.4956 confidence indicates that financial vocabulary alone does not establish direction.

Length slices provide a small robustness check without changing the model. Sentences are grouped at 25 whitespace-separated words. This grouping is descriptive, not an optimized threshold. It does not identify whether truncation at 128 WordPiece tokens actually occurred, and the two token-count definitions should not be equated.

Fig. 5. Lexical model confusion matrix in counts and normalized within the true class.

Fig. 6. Compact BERT confusion matrix. Row normalization exposes minority-class errors despite unequal supports.

A practical pilot should route model outputs through a review interface that retains the original sentence. Confidence can help order a queue, but a large softmax value is not proof of correctness. This project does not calibrate probabilities or choose a review threshold, and the demo's default argmax label is not a business cost optimum. Threshold selection would require agreed costs and validation evidence, followed by a newly locked deployment evaluation.

IX. REPRODUCIBILITY AND DEMONSTRATION

The project targets Python 3.10 and preserves the original EDA environment. A separate training environment pins PyTorch 2.5.1, Transformers 4.46.3, scikit-learn 1.5.2 and the direct notebook dependencies; the full resolved dependency list is saved as requirements-lock.txt. Actual execution uses CPU tensors, four PyTorch threads and deterministic algorithms. Local hardware is Apple silicon. Package and platform information are recorded with the frozen selection, and run durations come from a monotonic timer.

Reproduction begins with the verified EDA notebook, which regenerates the ignored split CSVs. A download script retrieves the compact checkpoint at the pinned upstream revision. The selection command runs the baseline grid followed by all neural trials; the evaluation command then opens the held-out set once. Figure and report builders read those recorded artifacts. The final executed notebook displays the trial table, learning curves, held-out metrics, predictions and actual demo outputs. Its default mode audits saved results; an explicit retraining mode runs the reusable pipeline in a fresh study copy.

Both the fitted lexical pipeline and all best neural checkpoints are saved locally. The callable inference class validates nonblank input, loads local files and returns the typed label/confidence contract. Neural inference runs in evaluation mode without gradients. The CLI demo accepts a sentence and supports a baseline comparison flag. This provides an offline defense demonstration after dependencies and checkpoint files are present; no paid API or hosted service is required.

Functional checks verify fixed partition sizes and non-overlap, correct macro averaging when a class is never predicted, saved-checkpoint reloads, invalid-input handling and recomputation of metrics from saved predictions. These tests address implementation correctness rather than model quality. The executed notebook must have a completed execution count for every code cell and no error output. Original proposal and EDA files remain available for comparison with the final scope.

X. LIMITATIONS AND RESPONSIBLE USE

The study uses one seed and a single random sentence split. Exact duplicate removal cannot establish independence of companies, news events or templates. Financial PhraseBank is a small historical English corpus, and the 75% agreement filter also narrows the annotation population. Its scores should not be presented as estimates for live multilingual news, social media or whole-document financial analysis. The checkpoint's pretraining corpus is not audited for overlap with the benchmark; unknown overlap is an additional uncertainty.

The compact architecture and short search budget constrain conclusions. BERT-base, domain-specific financial encoders, class-weighted neural loss, calibration and repeated-seed training are untested. The frozen ablation changes the learning rate as well as encoder adaptation. The bootstrap interval excludes retraining variance. Length slices are coarse, and no demographic fairness claim can be supported without appropriate annotations. These are limits of the evidence, not future results.

The dataset is distributed under CC BY-NC-SA 3.0 [6], while original repository code is MIT. Raw data and derivative prediction files are kept out of version control; trained task weights remain local pending any redistribution review. All public source and checkpoint provenance is cited. No remote push, hosting or LMS submission is part of this completion. Team members should inspect the code and rehearse the defense, disclose assistance according to course policy and avoid representing unperformed manual or collaborative work as completed.

XI. CONCLUSION

OutSentimented completes a reproducible baseline-to-transformer comparison with saved weights and honest held-out evaluation. The lexical and compact neural macro-F1 scores are 0.8013 and 0.7623, respectively, on the fixed 518-sentence test. The experiment demonstrates the value of a strong baseline and transparent scope reporting. The next justified study would use issuer-grouped or chronological data, repeated seeds and calibrated analyst-review criteria, with a new test set held aside throughout development.

REFERENCES

[1] P. Malo et al., "Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts," JASIST, vol. 65, no. 4, pp. 782-796, 2014. https://arxiv.org/abs/1307.5336.

[2] J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL-HLT, pp. 4171-4186, 2019. https://aclanthology.org/N19-1423/.

[3] I. Turc et al., "Well-Read Students Learn Better: On the Importance of Pre-training Compact Models," arXiv:1908.08962, 2019.

[4] P. Bhargava, A. Drozd, and A. Rogers, "Generalization in NLI: Ways (Not) To Go Beyond Simple Heuristics," arXiv:2110.01518, 2021.

[5] Prajjwal1, "bert-tiny" model card and pinned checkpoint. https://huggingface.co/prajjwal1/bert-tiny. Accessed Dec. 20, 2026.

[6] P. Takala, "Financial PhraseBank" dataset card and source archive. https://huggingface.co/datasets/takala/financial_phrasebank. CC BY-NC-SA 3.0. Accessed Dec. 20, 2026.

[7] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, vol. 12, pp. 2825-2830, 2011. Software v1.5.2.

[8] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS, 2019. Software v2.5.1.

[9] T. Wolf et al., "Transformers: State-of-the-Art Natural Language Processing," EMNLP System Demonstrations, pp. 38-45, 2020. Software v4.46.3.
