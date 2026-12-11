"""Issue triage API: classifies a GitHub issue as bug / documentation / enhancement.

The model was trained on text with title tags and template headings removed,
so the same cleaning is applied here before classifying.
"""
import os
import re

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "model_cleaned")
THRESHOLD = float(os.getenv("THRESHOLD", "0.8"))
# Same order as training: sorted label names
LABELS = ["bug", "documentation", "enhancement"]

TAG = re.compile(
    r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:",
    re.I,
)


def clean(text: str) -> str:
    text = TAG.sub("", text, count=1)
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", text)


tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

app = FastAPI(title="IssueTriage-Router API")


class Issue(BaseModel):
    title: str = Field(..., max_length=500)
    body: str = Field("", max_length=20000)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_DIR, "threshold": THRESHOLD}


@app.post("/classify")
def classify(issue: Issue):
    text = clean(issue.title + "\n\n" + issue.body)
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    conf, idx = probs.max(dim=0)
    return {
        "label": LABELS[int(idx)],
        "confidence": round(float(conf), 4),
        "scores": {LABELS[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "route": "small_model" if float(conf) >= THRESHOLD else "needs_llm",
    }