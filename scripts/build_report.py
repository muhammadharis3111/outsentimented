import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import BaseDocTemplate, Frame, FrameBreak, Image, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle

root = Path(__file__).resolve().parents[1]
out = root / "artifacts"
read = lambda n: json.loads((out / "metrics" / n).read_text())
test, selected, baseline, trials = read("test_results.json"), read("neural_selected.json"), read("baseline_selected.json"), read("neural_trials.json")
nn = selected["name"]
b, a = test["baseline"], test[nn]
f = lambda n: f"{n:.4f}"
styles = {
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, spaceAfter=6),
    "head": ParagraphStyle("head", fontName="Times-Roman", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=7),
    "sub": ParagraphStyle("sub", fontName="Times-Italic", fontSize=10, leading=12, spaceBefore=6, spaceAfter=5),
    "small": ParagraphStyle("small", fontName="Times-Roman", fontSize=8, leading=9.4, spaceAfter=5),
    "title": ParagraphStyle("title", fontName="Times-Roman", fontSize=22, leading=24, alignment=TA_CENTER, spaceAfter=10),
    "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=11, leading=13, alignment=TA_CENTER),
}
story, source = [], []
figure_number = 0
def para(text, style="body"):
    source.append(text)
    story.append(Paragraph(text, styles[style]))
def head(text):
    para(text, "head")
def table(rows, widths=None):
    cells = [[Paragraph(escape(str(x)), styles["small"]) for x in row] for row in rows]
    t = Table(cells, colWidths=widths, hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE",(0,0),(-1,0),.7,colors.black),("LINEBELOW",(0,0),(-1,0),.5,colors.black),("LINEBELOW",(0,-1),(-1,-1),.7,colors.black),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3)]))
    story.extend([t,Spacer(1,7)])
def image(name, caption, width=247):
    global figure_number
    figure_number += 1
    from PIL import Image as PILImage
    path = out / "figures" / name
    w,h = PILImage.open(path).size
    story.append(Image(str(path),width=width,height=width*h/w))
    para(f"Fig. {figure_number}. " + re.sub(r"^Fig\. \d+\. ", "", caption),"small")
def page():
    story.append(PageBreak())

para("OutSentimented: Reproducible Financial Sentiment<br/>Classification with TF-IDF and Compact BERT", "title")
para("Muhammad Haris (FA23-BBD-094) and Sobia Rauf (FA23-BBD-133)<br/>BS Business Data Analytics, Department of Management Sciences<br/>MGT488 Advanced Deep Learning - Final Technical Report", "author")
story.append(FrameBreak())
para(f"<b>Abstract - </b>Financial sentiment classification can support an analyst's first-pass review of news, but architectural complexity alone does not establish utility. This project compares a train-only TF-IDF logistic-regression pipeline with a fine-tuned compact pretrained BERT on Financial PhraseBank at 75% annotator agreement. Exact deduplication leaves 3,448 sentences, partitioned into 2,413 training, 517 validation and 518 held-out test sentences. Eight lexical trials, two neural learning-rate trials and one frozen-encoder ablation use validation macro F1. Choices are recorded before test evaluation. The selected lexical model obtains test accuracy {f(b['accuracy'])} and macro F1 {f(b['macro_f1'])}; the selected BERT-tiny obtains {f(a['accuracy'])} and {f(a['macro_f1'])}, respectively. Saved checkpoints, complete histories, an executed notebook and a local demo make the comparison inspectable. The study uses one seed and one random sentence split; it does not establish out-of-time performance, calibrated confidence or realized business savings.")
para("<b>Index Terms - </b>financial sentiment, BERT, transfer learning, TF-IDF, reproducibility, analyst triage.")
head("I. INTRODUCTION")
para("Financial news creates a repeated interpretation task: an analyst must decide whether a sentence describes a favorable, unfavorable or neutral development for the firm concerned. A sentence about declining costs may be favorable even though the direction word is negative. A report of higher revenue may be less informative than a forecast downgrade. A useful classifier must therefore learn the relation between language and financial context rather than rely on a generic positive-word count.")
para("OutSentimented addresses a deliberately narrow version of that problem. Its input is one English financial sentence. Its output is one of three labels and a confidence score. The intended workflow is triage: organize a queue and let a person review ambiguous or consequential items. The system does not infer future returns, recommend positions, summarize complete articles or execute trades. These boundaries keep the task aligned with the available sentence-level supervision.")
para("The research question is whether a small contextual transformer improves over a conventional lexical model under the same fixed data partitions. A second question concerns computational cost: if the neural model is slower or less accurate, its use must be justified by evidence rather than by the appeal of the architecture. We therefore include a majority-class reference, validation-only selection, class-level evaluation and resource measurements.")
head("II. BACKGROUND AND CONTRIBUTIONS")
para("Malo et al. introduce the finance phrase-bank and discuss the difficulty of assigning sentiment using isolated lexical polarity [1]. BERT learns bidirectional representations that can be adapted to downstream classification [2]. Compact pretrained variants make this approach accessible at smaller computational budgets [3]. The specific public checkpoint used here is attributed to its model card and associated conversion work [4], [5]. These sources motivate the comparison; their published benchmark scores are not treated as this project's results.")
para("The project's contribution is an auditable local experiment rather than a new pretraining method. It connects a verified archive and preserved EDA to modular training, a separately gated test stage and an offline callable classifier. Full validation histories are retained, including unsuccessful settings. The final artifacts expose failure modes and limitations alongside aggregate metrics. This evidence supports a defensible course project without claiming a universal ranking between linear models and transformers.")
para("The business decision is whether this level of evidence justifies a prospective analyst pilot. A score above a majority baseline establishes that the system learns more than class prevalence, but it does not establish the value of a review queue. That value depends on the cost of missed adverse news, the burden of false alerts and the frequency of unfamiliar language. We measure the technical quantities available in the corpus and leave those unobserved business quantities unclaimed.")
para("Three design choices follow from this decision. First, a conventional supervised model supplies a credible alternative with lower storage and inference costs. Second, equal class weighting in the selection metric prevents neutral accuracy from dominating the development objective. Third, error examples retain their annotated labels, even where financial interpretation is debatable. Relabeling an inconvenient held-out example after inspection would make the final score less interpretable. A future annotation study should instead define its own adjudication process and evaluation population.")
page()
head("III. DATA AND PREPROCESSING")
para("Financial PhraseBank supplies short financial-news statements with sentiment annotations [1], [6]. We use only the 75% agreement configuration. The existing EDA downloads the original archive, verifies its SHA-256 against the recorded digest and checks the expected configuration size. There are 3,453 raw rows: 420 negative, 2,146 neutral and 887 positive. The audit identifies no missing or blank fields and no exact duplicate sentence with conflicting labels.")
para("Five duplicate excess rows are removed, all neutral. The resulting 3,448 distinct strings contain 420 negative, 2,141 neutral and 887 positive sentences. Neutral accounts for approximately 62% of this corpus. Accuracy can therefore reward a classifier that largely ignores minority classes. Macro F1 is used for selection because it averages the three per-class F1 values with equal weight.")
para("TABLE I. FIXED STRATIFIED PARTITIONS", "small")
table([["Split","Negative","Neutral","Positive","Total"],["Train",294,1498,621,2413],["Validation",63,321,133,517],["Test",63,322,133,518]], [57,48,48,48,46])
para("The Week 8 splitting procedure is preserved. It first separates 15% for test with seed 42 and label stratification, then takes 517 validation records from the remainder with the same seed. Pairwise exact-sentence intersections are empty. Partition CSV digests are stored in the frozen selection manifest and checked before test evaluation. This protects the experiment against accidental data replacement between selection and reporting.")
para("No stemming, sentiment lexicon replacement or label-dependent cleaning is applied. The lexical pipeline lowercases through the vectorizer and uses its standard word-token pattern. The neural pipeline uses the checkpoint's uncased WordPiece vocabulary. Padding and truncation produce 128 token positions, including special tokens. A sentence longer than that limit loses its tail. The two pipelines consequently use different representations of the same original strings, which is part of the intended model comparison.")
para("Only training records fit the TF-IDF vocabulary, inverse-document-frequency weights and logistic-regression coefficients. Neural gradients also use only training records. Validation records select hyperparameters and checkpoints but never contribute gradients. The final models are not refit on the combined training and validation sets, so the saved checkpoints evaluated on test are exactly those selected during development.")
head("IV. EXPERIMENTAL PROTOCOL")
para("The evaluation unit is a sentence, and the unit of separation is an exact text string. This is not a company-grouped, event-grouped or chronological experiment. A shared company name, recurring report template or paraphrased event may appear in more than one partition. The initial EDA also inspects corpus-level descriptive statistics. These choices limit the strength of any claim that the test set represents unseen market conditions, even though test predictions are not used for tuning.")
para("Model selection and evaluation are separate program stages. The selection stage saves the winning baseline and neural checkpoints and writes a timestamped manifest. The evaluation stage requires that manifest, verifies all partition hashes and refuses to overwrite an existing test-result file. Prediction CSVs are kept locally for error inspection. No architecture or hyperparameter modification follows the held-out inspection in this completed study.")
para("For a class k, precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is their harmonic mean. Macro precision, recall and F1 are calculated by averaging the corresponding class metrics, not by taking the harmonic mean of the two macro averages. The label order is fixed as negative, neutral and positive, including when a model predicts none of a class. Undefined precision is assigned zero rather than silently dropping the class.")
para("A majority-neutral classifier provides a transparent lower reference. Both selected learned models receive the same 518 held-out sentences. We also use a paired bootstrap with 2,000 seed-42 resamples to describe uncertainty in their macro-F1 difference. The same sentence indices are drawn for both models. This interval conditions on the fitted models and available split; it does not include retraining variation or distribution shift.")
image("class_distribution.png","Unique sentence counts after exact duplicate removal. Neutral remains the dominant class.")
para("Preprocessing choices also affect interpretability. A high agreement subset reduces some ambiguity but excludes examples on which annotators disagree more often. It should not be mistaken for an unbiased sample of every financial communication. The corpus's fixed label inventory describes annotated sentence sentiment rather than the magnitude or duration of an event's financial impact. We therefore do not convert predicted classes into prices, risk scores or recommendations.")
para("Because both models reuse the same split, their paired differences are more interpretable than scores assembled from unrelated published studies. Nevertheless, comparable data access does not imply equal model capacity or equal computational budget. We report the search space explicitly rather than describe the selected configurations as globally optimal.")
page()
head("V. MODEL ARCHITECTURES")
para("The comparison baseline is a scikit-learn Pipeline consisting of TF-IDF and multinomial logistic regression [7]. Sublinear term frequency reduces the relative influence of repeated words. Terms must occur in at least two training documents, and the vocabulary is capped at 20,000 features. Regularization controls the coefficient magnitude. Balanced class weights, when enabled, give higher per-example loss weight to the minority classes using training frequencies only.")
para("The eight baseline trials form a full grid: unigram versus unigram-and-bigram features, inverse regularization C in {1, 4}, and class weight in {none, balanced}. The maximum solver iteration count is 1,500. The selected model uses unigrams, C=4 and balanced weights. Minimum document frequency and feature cap are fixed in this completed grid; the broader Week 8 plan to vary them is not represented as an experiment that occurred.")
para("The advanced model is pretrained BERT-tiny, a compact member of the BERT family [2]-[5]. It has two bidirectional transformer encoder layers, hidden width 128, two attention heads per layer and feed-forward width 512. Token, positional and segment embeddings feed the encoders. A pooled classification-token representation passes through dropout and a three-output classification head. Softmax produces the reported probabilities. The model contains 4,386,307 parameters after adding the task head.")
para("The classifier head starts from a random initialization; the encoder loads the public pretrained checkpoint. All layers are updated in the two full fine-tuning trials. The exact upstream revision is 6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837. The unmodified source files remain separate from saved task checkpoints. The model card identifies the checkpoint's MIT license [5]. Dataset licensing remains independent.")
para("This implementation changes the original proposal, which named KerasHub BERT-base. The available TensorFlow environment exposed only a CPU device, and the separate PyTorch smoke test also reported no available MPS device within this execution environment. Compact BERT was chosen to allow a complete local study. The result is a trained transformer comparison, not evidence about the untrained 110-million-parameter BERT-base proposal.")
head("VI. OPTIMIZATION AND ABLATION")
para("All neural runs use seed 42, batches of 32, AdamW, weight decay 0.01 and gradient-norm clipping at 1.0. Learning rate warms up for 10% of the planned updates and then decays linearly across an eight-epoch budget. Dropout follows the checkpoint configuration at 0.1. The objective is unweighted cross-entropy. The two fully adapted runs compare starting learning rates 2e-5 and 1e-4. The final partial batch is included.")
para("After each epoch, validation macro F1 determines whether to save a checkpoint. A strict improvement larger than 1e-8 replaces the current best; ties retain the earlier checkpoint. Training stops after two non-improving epochs or eight completed epochs. The saved best checkpoint is restored for evaluation. Training accuracy is measured online with dropout active, whereas validation is computed in evaluation mode; a direct train-validation gap includes that measurement difference.")
para("The frozen-encoder ablation disables gradients for all BERT encoder parameters and trains only the task head at learning rate 1e-3. This tests whether adapting the representation is useful under the chosen practical training settings. Since its learning rate differs from the full runs and encoder dropout remains active during training, it is not a controlled causal estimate of encoder updating alone. No random-initialization or larger-model ablation is claimed.")
para("TABLE II. COMPLETED VALIDATION TRIALS", "small")
table([["Neural run","Best epoch","Macro F1","Seconds"]]+[[t["name"],t["best_epoch"],f(t["validation_macro_f1"]),f"{t['seconds']:.1f}"] for t in trials],[101,44,52,50])
para(f"The selected full neural configuration is {nn}, with best validation macro F1 {f(selected['validation_macro_f1'])} at epoch {selected['best_epoch']}. The baseline's selected validation macro F1 is {f(baseline['validation_macro_f1'])}. All candidate settings and epoch histories are preserved in machine-readable JSON, so unsuccessful optimization is visible alongside the selected run.")
image("validation_comparison.png","Best validation scores for the selected lexical model and all three neural trials. The frozen setting is an ablation.")
para("The learning-rate comparison shows sensitivity to optimization budget. The 2e-5 run reaches only 0.4413 validation macro F1; the 1e-4 run reaches 0.7674. The frozen-encoder maximum is 0.3935, despite training the head at a larger learning rate. These outcomes support using full adaptation within this limited experiment. They do not show that freezing is intrinsically inferior under every pooling, regularization or training-duration choice.")
para("The selected full run reaches its best score at the final budgeted epoch. This is evidence of a budget boundary, not proof of convergence to an optimum. Extending the budget after examining test results would require a new evaluation design. The completed comparison instead preserves the originally implemented search limit and reports the remaining optimization uncertainty.")
page()
head("VII. HELD-OUT RESULTS")
para("TABLE III. TEST PERFORMANCE ON 518 SENTENCES", "small")
table([["Model","Acc.","Macro P","Macro R","Macro F1"]]+[[name]+[f(test[k][m]) for m in ["accuracy","macro_precision","macro_recall","macro_f1"]] for k,name in [("majority","Majority"),("baseline","TF-IDF + LR"),(nn,"BERT-tiny")]],[65,43,46,46,47])
para(f"On the fixed held-out set, TF-IDF logistic regression obtains macro F1 {f(b['macro_f1'])}, compared with {f(a['macro_f1'])} for compact BERT. Accuracy is {f(b['accuracy'])} and {f(a['accuracy'])}, respectively. These are measured outcomes of the selected saved models. No claim is made that greater architectural complexity guarantees a better score or that this comparison transfers to a differently sized transformer.")
image("test_comparison.png","Fig. 1. Held-out accuracy and macro F1; values originate in the recorded test-result file.")
para("TABLE IV. PER-CLASS PRECISION / RECALL / F1", "small")
table([["Model and class","P","R","F1","n"]]+[[tag+" "+lab]+[f(res["per_class"][lab][m]) for m in ["precision","recall","f1-score"]]+[int(res["per_class"][lab]["support"])] for tag,res in [("LR",b),("BERT",a)] for lab in ["negative","neutral","positive"]],[92,43,43,43,26])
para("Per-class performance makes the operational asymmetry explicit. A negative sentence assigned neutral may be deprioritized by a review queue. Conversely, neutral sentences assigned negative increase analyst workload. The table therefore supports interpretation beyond aggregate accuracy. The negative-class denominator is only 63, so changing a few predictions materially changes its estimated recall.")
image("selected_curves.png","Fig. 2. Selected neural run: cross-entropy and accuracy by completed epoch. Dashed lines indicate validation. The restored checkpoint is selected by macro F1.")
ci = test["paired_bootstrap"]["neural_minus_baseline_macro_f1_ci95"]
para(f"The paired bootstrap 95% percentile interval for neural minus baseline macro F1 is [{f(ci[0])}, {f(ci[1])}]. The observed difference is {f(a['macro_f1']-b['macro_f1'])}. Resampling is performed after model choices are fixed and is descriptive uncertainty analysis, not an additional tuning signal. A new random seed or issuer-grouped split could yield a different comparison.")
para(f"Baseline search takes {baseline['search_seconds']:.2f} seconds, while the three neural runs total {sum(t['seconds'] for t in trials):.1f} seconds, excluding download and initial imports. On this local CPU run, batched model inference averages {b['milliseconds_per_sentence_batched']:.3f} ms per sentence for the baseline and {a['milliseconds_per_sentence_batched']:.3f} ms for BERT. These measurements exclude loading and BERT tokenization, include batch overhead and are not request-latency service-level estimates.")
para(f"The saved baseline occupies {b['artifact_bytes']/1e6:.2f} MB, while the selected neural model directory occupies {a['artifact_bytes']/1e6:.2f} MB using decimal units. The latter includes tokenizer and configuration files. Neither figure includes the Python environment or original pretrained source checkpoint. The baseline offers a useful speed and storage reference when deciding whether a neural deployment warrants further investment.")
page()
head("VIII. ERRORS AND OPERATIONAL INTERPRETATION")
for key, title in [("baseline","Lexical model"),(nn,"Compact BERT")]:
    cm = test[key]["confusion_matrix"]
    para(f"<i>{title}.</i> Of 63 negative test records, {cm[0][1]} are labeled neutral and {cm[0][2]} positive. Of 133 positive records, {cm[2][1]} are labeled neutral and {cm[2][0]} negative. The neutral row contains {cm[1][0]} false negative-alert assignments and {cm[1][2]} positive assignments. Here 'false negative-alert assignment' means an erroneous negative prediction on neutral text; it must not be confused with a missed negative-class example.")
    para(f"CONFUSION COUNTS: {title.upper()} (ROWS TRUE, COLUMNS PREDICTED)","small")
    table([["True / predicted","Neg.","Neu.","Pos."]]+[[lab]+row for lab,row in zip(["Negative","Neutral","Positive"],cm)],[100,49,49,49])
para("We inspected confident mistakes after evaluation to understand the behaviors the aggregate scores hide. The following examples are selected for explanation and are not a random sample of errors. They do not establish the prevalence of an error category. Source sentences remain in ignored local prediction files; short excerpts below serve as attributed error-analysis examples from Financial PhraseBank [1], [6].")
review = json.loads((out / "metrics/error_review.json").read_text())
for item in review:
    para(f"<b>{escape(item['model'])}: {escape(item['truth'])} to {escape(item['predicted'])}.</b> {escape(item['excerpt'])} {escape(item['analysis'])}")
para("Length slices provide a small robustness check without changing the model. Sentences are grouped at 25 whitespace-separated words. This grouping is descriptive, not an optimized threshold. It does not identify whether truncation at 128 WordPiece tokens actually occurred, and the two token-count definitions should not be equated.")
table([["Model / length","n","Accuracy"]]+[[tag+" "+group,str(row["n"]),f(row["accuracy"])] for tag,res in [("LR",b),("BERT",a)] for group,row in res["length_slices"].items()],[157,38,52])
image("baseline_confusion.png","Lexical model confusion matrix in counts and normalized within the true class.")
image(f"{nn}_confusion.png","Compact BERT confusion matrix. Row normalization exposes minority-class errors despite unequal supports.")
para("A practical pilot should route model outputs through a review interface that retains the original sentence. Confidence can help order a queue, but a large softmax value is not proof of correctness. This project does not calibrate probabilities or choose a review threshold, and the demo's default argmax label is not a business cost optimum. Threshold selection would require agreed costs and validation evidence, followed by a newly locked deployment evaluation.")
page()
head("IX. REPRODUCIBILITY AND DEMONSTRATION")
para("The project targets Python 3.10 and preserves the original EDA environment. A separate training environment pins PyTorch 2.5.1, Transformers 4.46.3, scikit-learn 1.5.2 and the direct notebook dependencies; the full resolved dependency list is saved as requirements-lock.txt. Actual execution uses CPU tensors, four PyTorch threads and deterministic algorithms. Local hardware is Apple silicon. Package and platform information are recorded with the frozen selection, and run durations come from a monotonic timer.")
para("Reproduction begins with the verified EDA notebook, which regenerates the ignored split CSVs. A download script retrieves the compact checkpoint at the pinned upstream revision. The selection command runs the baseline grid followed by all neural trials; the evaluation command then opens the held-out set once. Figure and report builders read those recorded artifacts. The final executed notebook displays the trial table, learning curves, held-out metrics, predictions and actual demo outputs. Its default mode audits saved results; an explicit retraining mode runs the reusable pipeline in a fresh study copy.")
para("Both the fitted lexical pipeline and all best neural checkpoints are saved locally. The callable inference class validates nonblank input, loads local files and returns the typed label/confidence contract. Neural inference runs in evaluation mode without gradients. The CLI demo accepts a sentence and supports a baseline comparison flag. This provides an offline defense demonstration after dependencies and checkpoint files are present; no paid API or hosted service is required.")
para("Functional checks verify fixed partition sizes and non-overlap, correct macro averaging when a class is never predicted, saved-checkpoint reloads, invalid-input handling and recomputation of metrics from saved predictions. These tests address implementation correctness rather than model quality. The executed notebook must have a completed execution count for every code cell and no error output. Original proposal and EDA files remain available for comparison with the final scope.")
head("X. LIMITATIONS AND RESPONSIBLE USE")
para("The study uses one seed and a single random sentence split. Exact duplicate removal cannot establish independence of companies, news events or templates. Financial PhraseBank is a small historical English corpus, and the 75% agreement filter also narrows the annotation population. Its scores should not be presented as estimates for live multilingual news, social media or whole-document financial analysis. The checkpoint's pretraining corpus is not audited for overlap with the benchmark; unknown overlap is an additional uncertainty.")
para("The compact architecture and short search budget constrain conclusions. BERT-base, domain-specific financial encoders, class-weighted neural loss, calibration and repeated-seed training are untested. The frozen ablation changes the learning rate as well as encoder adaptation. The bootstrap interval excludes retraining variance. Length slices are coarse, and no demographic fairness claim can be supported without appropriate annotations. These are limits of the evidence, not future results.")
para("The dataset is distributed under CC BY-NC-SA 3.0 [6], while original repository code is MIT. Raw data and derivative prediction files are kept out of version control; trained task weights remain local pending any redistribution review. All public source and checkpoint provenance is cited. No remote push, hosting or LMS submission is part of this completion. Team members should inspect the code and rehearse the defense, disclose assistance according to course policy and avoid representing unperformed manual or collaborative work as completed.")
head("XI. CONCLUSION")
para(f"OutSentimented completes a reproducible baseline-to-transformer comparison with saved weights and honest held-out evaluation. The lexical and compact neural macro-F1 scores are {f(b['macro_f1'])} and {f(a['macro_f1'])}, respectively, on the fixed 518-sentence test. The experiment demonstrates the value of a strong baseline and transparent scope reporting. The next justified study would use issuer-grouped or chronological data, repeated seeds and calibrated analyst-review criteria, with a new test set held aside throughout development.")
head("REFERENCES")
refs = [
    '[1] P. Malo et al., "Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts," JASIST, vol. 65, no. 4, pp. 782-796, 2014. https://arxiv.org/abs/1307.5336.',
    '[2] J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," NAACL-HLT, pp. 4171-4186, 2019. https://aclanthology.org/N19-1423/.',
    '[3] I. Turc et al., "Well-Read Students Learn Better: On the Importance of Pre-training Compact Models," arXiv:1908.08962, 2019.',
    '[4] P. Bhargava, A. Drozd, and A. Rogers, "Generalization in NLI: Ways (Not) To Go Beyond Simple Heuristics," arXiv:2110.01518, 2021.',
    '[5] Prajjwal1, "bert-tiny" model card and pinned checkpoint. https://huggingface.co/prajjwal1/bert-tiny. Accessed Dec. 20, 2026.',
    '[6] P. Takala, "Financial PhraseBank" dataset card and source archive. https://huggingface.co/datasets/takala/financial_phrasebank. CC BY-NC-SA 3.0. Accessed Dec. 20, 2026.',
    '[7] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, vol. 12, pp. 2825-2830, 2011. Software v1.5.2.',
    '[8] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS, 2019. Software v2.5.1.',
    '[9] T. Wolf et al., "Transformers: State-of-the-Art Natural Language Processing," EMNLP System Demonstrations, pp. 38-45, 2020. Software v4.46.3.',
]
for r in refs:
    para(escape(r),"small")
W,H=612,792
def footer(c,doc):
    c.setFont("Times-Roman",8)
    c.drawCentredString(W/2,27,str(doc.page))
left,gap,col=45,18,252
regular=[Frame(left,42,col,708,id="left",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),Frame(left+col+gap,42,col,708,id="right",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
first=[Frame(45,620,522,135,id="title",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),Frame(left,42,col,565,id="first-left",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),Frame(left+col+gap,42,col,565,id="first-right",leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
doc=BaseDocTemplate(str(root / "reports/OutSentimented_Final_Report.pdf"),pagesize=(W,H),title="OutSentimented Final Technical Report",author="Muhammad Haris and Sobia Rauf")
doc.addPageTemplates([PageTemplate(id="First",frames=first,onPage=footer,autoNextPageTemplate="Body"),PageTemplate(id="Body",frames=regular,onPage=footer)])
doc.build(story)
(root / "reports/OutSentimented_Final_Report_Source.md").write_text("\n\n".join(source)+"\n")
print("Built final report")
