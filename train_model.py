
import pandas as pd
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from preprocess import clean_text

# Create models folder
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Clean dataset
df = df.dropna()
df = df.drop_duplicates()

# Convert labels
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Split data
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build AI model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", MultinomialNB(alpha=0.5))
])

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate model
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "classification_report": classification_report(
        y_test, y_pred, target_names=["Ham", "Spam"]
    )
}

# Save model and metrics
joblib.dump(model, "models/spam_model.pkl")

with open("models/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Model training completed!")
print("Accuracy:", metrics["accuracy"])
print("F1 Score:", metrics["f1_score"])
