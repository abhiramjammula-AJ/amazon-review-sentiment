"""Text cleaning used by both training and the Streamlit app."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

NLTK_PACKAGES = ["stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"]

# Words that carry sentiment, so they are kept even though NLTK lists some as stopwords.
KEEP_WORDS = {
    "not", "no", "never", "bad", "good", "best", "worst", "awful", "terrible", "amazing",
    "poor", "great", "excellent", "happy", "disappointed", "unhappy", "satisfied", "unsatisfied",
    "recommend", "value", "money", "waste", "problem", "issue", "fast", "slow", "smooth", "trust",
    "comfortable", "cheap", "expensive", "perfect", "camera", "display", "sound", "touch",
    "storage", "processor", "ram", "performance", "pubg", "gaming", "play", "game", "easy",
    "difficult", "simple", "complicated", "yes", "hate", "loved", "liked", "hated",
}

# Domain words and typos that appear in almost every review and say nothing about sentiment.
DOMAIN_STOPWORDS = {
    "aa", "yr", "phoneand", "phonegood", "phonei", "phoneit", "phonemain", "phoneno",
    "phoneoverall", "phonepay", "phonephone", "phonescreen", "phonethe", "phonevery",
    "phonedont", "ph", "phn", "phon", "pre", "preinstalled", "preloaded", "okbattery", "oke",
    "okok", "school", "paid", "review", "tube", "dont", "go", "by", "many", "may", "might",
    "according", "pls", "plz", "using", "purchased", "purchasing", "received", "buy", "bought",
    "would", "even", "really", "phone", "mobile", "product", "device", "screen", "battery",
}


def download_nltk_data():
    for pkg in NLTK_PACKAGES:
        nltk.download(pkg, quiet=True)


_lemmatizer = None
_stopwords = None


def clean_text(text: str) -> str:
    """Lowercase, keep letters only, drop stopwords, lemmatise."""
    global _lemmatizer, _stopwords
    if _lemmatizer is None:
        _lemmatizer = WordNetLemmatizer()
        _stopwords = (set(stopwords.words("english")) - KEEP_WORDS) | DOMAIN_STOPWORDS
    text = re.sub(r"[^a-z\s]", "", str(text).lower())
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in word_tokenize(text) if w not in _stopwords]
    return " ".join(_lemmatizer.lemmatize(w) for w in tokens)


def rating_to_label(rating: int) -> str:
    if rating > 3:
        return "Positive"
    if rating < 3:
        return "Negative"
    return "Neutral"
