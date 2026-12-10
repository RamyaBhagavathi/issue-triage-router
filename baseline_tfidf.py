"""Baseline: TF-IDF + Logistic Regression.

Train on pandas, numpy and scikit-learn. Test two ways:
  1) on a random 20% of those same repos      (easy: the model has seen similar projects)
  2) on matplotlib, which it has never seen   (hard: this is the honest test)

Run:  python baseline_tfidf.py
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/dataset.csv")
TEST_REPO = "matplotlib/matplotlib"

seen = df[df["repo"] != TEST_REPO]
unseen = df[df["repo"] == TEST_REPO]

train, same_test = train_test_split(seen, test_size=0.2, random_state=42, stratify=seen["type"])

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000),
    LogisticRegression(max_iter=1000),
)
model.fit(train["text"], train["type"])

for name, test in [("Same repos (random 20%)", same_test), (f"Unseen repo: {TEST_REPO}", unseen)]:
    pred = model.predict(test["text"])
    print(f"\n===== {name} | {len(test)} issues =====")
    print("Accuracy:", round(accuracy_score(test["type"], pred), 3))
    print("Macro F1:", round(f1_score(test["type"], pred, average="macro"), 3))
    print(classification_report(test["type"], pred, digits=3))
    labels = sorted(df["type"].unique())
    print("Confusion matrix (rows = true, columns = predicted):", labels)
    print(confusion_matrix(test["type"], pred, labels=labels))