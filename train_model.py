
import pandas as pd
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = "dataset"
MODEL_DIR = "model"

# Load datasets
fake = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
real = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))

# Check required columns
required = {"title", "text"}

for name, df in [("Fake.csv", fake), ("True.csv", real)]:
    if not required.issubset(df.columns):
        raise ValueError(f"{name} must contain title and text columns")

# Assign labels: Fake = 0, Real = 1
fake["label"] = 0
real["label"] = 1

# Combine title and article text
data = pd.concat([fake, real], ignore_index=True)
data = data[["title", "text", "label"]].dropna()

data["news"] = (
    data["title"].astype(str) + " " +
    data["text"].astype(str)
)

# Remove duplicate articles before splitting
data["news"] = data["news"].str.strip()
data = data[data["news"].str.len() > 0]
data = data.drop_duplicates(subset=["news"])

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["news"] = data["news"].apply(clean_text)
data = data[data["news"].str.len() > 0]

print("Total articles:", len(data))
print("Fake articles:", (data["label"] == 0).sum())
print("Real articles:", (data["label"] == 1).sum())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data["news"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# TF-IDF features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train classifier
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
predictions = model.predict(X_test_vec)

print(f"\nAccuracy: {accuracy_score(y_test, predictions):.2%}")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Fake News", "Real News"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

# Save model and vectorizer
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, os.path.join(MODEL_DIR, "fake_news_model.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

print("\nUpdated model and vectorizer saved successfully!")
