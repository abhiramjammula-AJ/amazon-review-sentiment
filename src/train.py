"""Train and evaluate the sentiment models.

Usage:
    python src/train.py                 # evaluate and save models to models/
    python src/train.py --translate     # also translate non-English reviews first (needs internet)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_text, download_nltk_data, rating_to_label

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "amazon_phone_reviews.xlsx"
MODELS = ROOT / "models"
SEED = 42


def translate_non_english(texts: pd.Series) -> pd.Series:
    from deep_translator import GoogleTranslator
    from langdetect import detect

    def one(t):
        try:
            return t if detect(t) == "en" else GoogleTranslator(source="auto", target="en").translate(t)
        except Exception:
            return t

    return texts.map(one)


def build_pipeline(class_weight=None):
    # The vectoriser sits inside the pipeline, so it only ever sees training data.
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 3), max_features=7000),
        LinearSVC(random_state=SEED, class_weight=class_weight),
    )


def evaluate(df: pd.DataFrame, name: str, class_weight=None):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=SEED, stratify=df["label"]
    )
    model = build_pipeline(class_weight).fit(X_train, y_train)
    pred = model.predict(X_test)
    cv = cross_val_score(
        build_pipeline(class_weight), df["clean"], df["label"],
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="f1_macro",
    )
    majority = y_test.value_counts(normalize=True).max()
    print(f"\n=== {name} ===")
    print(f"Majority-class baseline accuracy: {majority:.3f}")
    print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}   test macro-F1: {f1_score(y_test, pred, average='macro'):.3f}")
    print(f"5-fold macro-F1: {cv.mean():.3f} +/- {cv.std():.3f}")
    print(classification_report(y_test, pred, digits=2))
    # Refit on all data for the app
    return build_pipeline(class_weight).fit(df["clean"], df["label"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--translate", action="store_true")
    args = parser.parse_args()

    download_nltk_data()
    df = pd.read_excel(DATA)
    df["text"] = df["title"].astype(str) + " " + df["body"].astype(str)
    if args.translate:
        df["text"] = translate_non_english(df["text"])
    df["clean"] = df["text"].map(clean_text)
    df["label"] = df["rating"].map(rating_to_label)
    print("Label counts:\n", df["label"].value_counts())

    binary = evaluate(df[df["label"] != "Neutral"], "Positive vs negative (neutral removed)")
    three = evaluate(df, "Three classes (class-balanced)", class_weight="balanced")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(binary, MODELS / "sentiment_binary.joblib")
    joblib.dump(three, MODELS / "sentiment_3class.joblib")
    print(f"\nSaved models to {MODELS}")


if __name__ == "__main__":
    main()
