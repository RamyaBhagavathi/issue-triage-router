# IssueTriage-Router

Classifies GitHub issues as bug, enhancement or documentation, and compares
a small trained model with an LLM on accuracy, speed and cost.

## Data
About 2,200 issues from 4 public repositories (pandas, numpy, scikit-learn,
matplotlib), collected with the official GitHub API. Only title, body and
label are kept. No usernames. Email-like text is removed.

## Baseline (TF-IDF + Logistic Regression)
Trained on pandas, numpy and scikit-learn.
- Same repos, random 20%: accuracy 0.924, macro F1 0.924
- Unseen repo (matplotlib): accuracy 0.856, macro F1 0.854

## Status
In progress: fine-tuned model, LLM comparison, confidence router, API.

## Run
python collect_issues.py <owner/repo> <max_issues> [label]
python build_dataset.py
python baseline_tfidf.py