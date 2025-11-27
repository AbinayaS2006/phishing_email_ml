# train_model.py

import pandas as pd
import re
import joblib
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline

# -------------------------------
# 1. NLTK Setup
# -------------------------------
try:
    nltk.data.find("corpora/stopwords")
except:
    nltk.download("stopwords")

STOPWORDS = set(stopwords.words("english"))
STEMMER = SnowballStemmer("english")

# -------------------------------
# 2. Text Preprocessing Function
# -------------------------------
def preprocess_text(text):
    """Clean and normalize email text."""
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove punctuation / special chars
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Tokenize
    tokens = text.split()

    # Remove stopwords and stem
    tokens = [STEMMER.stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]

    return " ".join(tokens)

# -------------------------------
# 3. Load Dataset
# -------------------------------
def load_data(path="data.csv"):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["text_clean"] = df["text"].apply(preprocess_text)
    return df

# -------------------------------
# 4. Main Training Script
# -------------------------------
def main():
    print("Loading dataset...")
    df = load_data("data.csv")

    X = df["text_clean"]
    y = df["label"].apply(lambda v: 1 if str(v).lower() == "phishing" else 0)

    # Train-test split
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline: TF-IDF + Logistic Regression
    print("Training model...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    print("\nEvaluating model...")
    y_pred = pipeline.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Save model
    print("\nSaving trained pipeline...")
    os.makedirs("model", exist_ok=True)
    joblib.dump(pipeline, "model/phishing_pipeline.pkl")

    print("\nModel saved to: model/phishing_pipeline.pkl")
    print("Training complete! 🎉")

# -------------------------------
# Run script
# -------------------------------
if __name__ == "__main__":
    main()
