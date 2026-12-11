"""IssueTriage-Router API: classify a GitHub issue with the small model."""
import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["bug", "documentation", "enhancement"]
MODEL_DIR = os.getenv("MODEL_DIR", "triage_model/triage_model")
THRESHOLD = float(os.getenv("THRESHOLD", "0.8"))

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

app = FastAPI(title="IssueTriage-Router")


class Issue(BaseModel):
    title: str = Field(..., max_length=500)
    body: str = Field("", max_length=20000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(issue: Issue):
    text = issue.title + "\n\n" + issue.body
    enc = tok(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    i = int(probs.argmax())
    conf = float(probs[i])
    return {
        "label": LABELS[i],
        "confidence": round(conf, 3),
        "scores": {l: round(float(p), 3) for l, p in zip(LABELS, probs)},
        "route": "small_model" if conf >= THRESHOLD else "needs_llm",
    }