# Amazon Smartphone Review Sentiment

Classifies Amazon smartphone reviews as positive, negative or neutral, with a TF-IDF + Linear SVM model and a Streamlit app. Built during my Data Scientist internship at AI Variant (Jun to Dec 2025).

**Headline result:** macro-F1 **0.92** (5-fold cross-validation) for positive vs negative, against a 59% majority-class baseline. Adding a neutral class drops macro-F1 to **0.67**, because neutral reviews are hard to tell apart (neutral F1 about 0.3).

## Data

[`data/amazon_phone_reviews.xlsx`](data/amazon_phone_reviews.xlsx): 1,440 reviews with a title, body and 1 to 5 star rating.

Labels come from the star rating: 4 to 5 = Positive (729), 1 to 2 = Negative (512), 3 = Neutral (199).

## Method

1. Join title and body. Optionally detect non-English reviews (27 of 1,440) and translate them to English.
2. Lowercase, keep letters only, remove stopwords (keeping sentiment words such as *not*, *never*, *worst*), and lemmatise. See [`src/preprocess.py`](src/preprocess.py).
3. TF-IDF on 1 to 3 word n-grams (7,000 features), then a Linear SVM. The vectoriser sits inside a scikit-learn pipeline, so it is fitted on training data only.
4. Evaluate on a stratified 20% held-out test set and with 5-fold cross-validation.

## Results

From `python src/train.py`, without translation:

| Task | Majority baseline | Test accuracy | Test macro-F1 | 5-fold macro-F1 |
| --- | --- | --- | --- | --- |
| Positive vs negative | 0.59 | 0.94 | 0.94 | 0.92 ± 0.02 |
| Positive / neutral / negative (class-balanced) | 0.51 | 0.79 | 0.66 | 0.67 ± 0.02 |

**What didn't work: the neutral class.** Three-star reviews mix praise and complaints ("good battery but average performance"), so their words overlap with both other classes. I also tried K-means clustering on the neutral reviews to find sub-groups. The silhouette score was about 0.001, which means there was no real cluster structure.

During the project I also compared KNN, logistic regression, Naive Bayes, random forest and XGBoost (all weaker than the Linear SVM), and tried labelling reviews with a pretrained DistilBERT model instead of using star ratings. I dropped that approach because it measures agreement with DistilBERT, not with what the customer actually said.

## Run it

```bash
pip install -r requirements.txt
python src/train.py              # prints the results above and saves models/
streamlit run app/app.py         # try the model on your own review
```

[`app/llm_app.py`](app/llm_app.py) is a zero-shot alternative using Gemini, which classifies a review and explains why. It needs a `GEMINI_API_KEY` environment variable.

## Repository structure

```
src/preprocess.py        text cleaning shared by training and the app
src/train.py             training, evaluation and model export
app/app.py               Streamlit app for the trained model
app/llm_app.py           Streamlit app using Gemini (zero-shot)
notebooks/exploration.ipynb   original exploration: EDA, word clouds, clustering of neutral reviews
data/                    review dataset
```

## Limitations

- The dataset is small (1,440 reviews), and every review is about smartphones.
- Star ratings are a noisy stand-in for sentiment.
- The exploration notebook fits TF-IDF on all of the data before splitting. `src/train.py` fixes this, and the scores barely change.

**Author:** Abhiram Jammula · [GitHub](https://github.com/abhiramjammula-AJ)
