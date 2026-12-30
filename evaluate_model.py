
import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real], ignore_index=True)
data = data[["title", "text", "label"]].dropna()
data["news"] = data["title"].astype(str) + " " + data["text"].astype(str)
data["news"] = data["news"].apply(clean_text)
data = data[data["news"].str.len() > 0]
data = data.drop_duplicates(subset=["news"])

_, X_test, _, y_test = train_test_split(
    data["news"], data["label"],
    test_size=0.2, random_state=42, stratify=data["label"]
)

model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

predictions = model.predict(vectorizer.transform(X_test))

print("\n===== MODEL EVALUATION REPORT =====")
print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
print("\nClassification Report:")
print(classification_report(
    y_test, predictions,
    labels=[0, 1],
    target_names=["Fake News", "Real News"],
    zero_division=0
))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))
