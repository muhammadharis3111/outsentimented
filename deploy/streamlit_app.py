"""Streamlit Community Cloud entry point; uses the delivered local checkpoints."""

import json
import logging
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from outsentimented.web import MAX_CHARACTERS, SentimentService


st.set_page_config(page_title="OutSentimented", page_icon="📊", layout="centered")


@st.cache_resource(show_spinner="Loading saved sentiment models…")
def load_service():
    return SentimentService()


def clear_result():
    st.session_state.pop("result", None)


def use_sample(sentence):
    st.session_state["sentence"] = sentence
    clear_result()


st.caption("FINANCIAL SENTIMENT · MODEL COMPARISON")
st.title("OutSentimented")
st.write("See how BERT-tiny and a TF-IDF baseline interpret the same financial sentence.")

samples = {
    "Profit rises": "Operating profit increased from the previous year.",
    "Sales decline": "The company reported a sharp decline in sales and a net loss.",
    "Meeting announced": "The company will hold its annual general meeting in April.",
}
for column, (label, sentence) in zip(st.columns(3), samples.items()):
    column.button(label, on_click=use_sample, args=(sentence,), use_container_width=True)

sentence = st.text_area(
    "English financial sentence",
    key="sentence",
    max_chars=MAX_CHARACTERS,
    height=140,
    placeholder="Enter a financial headline or sentence…",
    on_change=clear_result,
)
analyze = st.button("Analyze sentiment", type="primary", use_container_width=True)
st.caption("Up to 2,000 characters. Confidence scores are uncalibrated.")

if analyze:
    clear_result()
    if not sentence.strip():
        st.warning("Enter an English financial sentence to analyze.")
    else:
        try:
            service = load_service()
            with st.spinner("Analyzing…"):
                st.session_state["result"] = service.analyze(sentence)
        except Exception:
            logging.exception("Sentiment analysis failed")
            st.error("Analysis is unavailable. Please try again later.")

result = st.session_state.get("result")
if result and result["sentence"] == sentence.strip():
    st.divider()
    for column, (key, title) in zip(
        st.columns(2), [("bert", "BERT-tiny"), ("baseline", "TF-IDF + logistic regression")]
    ):
        prediction = result["predictions"][key]
        with column:
            st.subheader(title)
            st.metric("Sentiment", prediction["label"].capitalize())
            st.progress(float(prediction["confidence"]))
            st.caption(f"Confidence: {prediction['confidence']:.1%}")
    if result["agreement"]:
        st.success("Both models agree.")
    else:
        st.info("The models disagree. Review the sentence in context.")
    st.caption(f"Model inference: {result['elapsed_ms']:.0f} ms")

with st.expander("About the models & measured results"):
    results = json.loads((ROOT / "artifacts/metrics/test_results.json").read_text())
    selected = json.loads((ROOT / "artifacts/metrics/neural_selected.json").read_text())["name"]
    st.table([
        {
            "Model": title,
            "Test accuracy": f"{results[key]['accuracy']:.2%}",
            "Test macro F1": f"{results[key]['macro_f1']:.4f}",
        }
        for key, title in [("baseline", "TF-IDF + logistic regression"), (selected, "BERT-tiny")]
    ])
    st.write(
        "Measured on 518 held-out Financial PhraseBank sentences from one random split. "
        "BERT-tiny uses a maximum of 128 tokens. Results may not generalize to new issuers, "
        "time periods, or languages. This educational demo is not investment advice."
    )
    st.markdown(
        "Dataset: [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) "
        "by Malo et al. (CC BY-NC-SA 3.0). Base model: "
        "[prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny)."
    )

st.caption("Muhammad Haris & Sobia Rauf · MGT488 Advanced Deep Learning")
