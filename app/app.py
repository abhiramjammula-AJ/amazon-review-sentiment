"""Streamlit app for the trained TF-IDF + Linear SVM sentiment model.

Run `python src/train.py` first, then: streamlit run app/app.py
"""
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean_text, download_nltk_data  # noqa: E402

MODELS = {
    "Positive / Negative": ROOT / "models" / "sentiment_binary.joblib",
    "Positive / Neutral / Negative": ROOT / "models" / "sentiment_3class.joblib",
}


@st.cache_resource
def load(path):
    download_nltk_data()
    return joblib.load(path) if path.exists() else None


st.title("Product Review Sentiment")
choice = st.radio("Model", list(MODELS))
model = load(MODELS[choice])
review = st.text_area("Enter a review:", height=150)

if st.button("Analyze"):
    if model is None:
        st.error("Model not found. Run `python src/train.py` first.")
    elif not review.strip():
        st.warning("Please enter a review.")
    else:
        st.success(f"Predicted sentiment: **{model.predict([clean_text(review)])[0]}**")
