"""Router test on cleaned text, using the saved model_cleaned and the saved Gemini answers."""
import json
import re
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

df = pd.read_csv("data/dataset.csv")
seen = df[df["repo"] != "matplotlib/matplotlib"]
unseen = df[df["repo"] == "matplotlib/matplotlib"].reset_index(drop=True)
train_all, _ = train_test_split(seen, test_size=0.2, random_state=42, stratify=seen["type"])
_, val = train_test_split(train_all, test_size=0.1, random_state=42, stratify=train_all["type"])
val = val.reset_index(drop=True)
labels = sorted(df["type"].unique())
label2id = {l: i for i, l in enumerate(labels)}

tag = re.compile(r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:", re.I)
def strip_all(t):
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", tag.sub("", t, count=1))

# the same 150 matplotlib issues as the Gemini run (50 per type, seed 42)
sample = pd.concat([unseen[unseen["type"] == t].sample(50, random_state=42)
                    for t in sorted(unseen["type"].unique())]).reset_index(drop=True)

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("model_cleaned")
model.eval()

def probs_for(frame, batch=32):
    texts = [strip_all(t) for t in frame["text"]]
    enc = tok(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            lg = model(input_ids=enc["input_ids"][i:i + batch],
                       attention_mask=enc["attention_mask"][i:i + batch]).logits
            out.append(torch.softmax(lg, dim=-1))
    return torch.cat(out).numpy()

def load(name):
    return {int(k): v for k, v in json.load(open(f"data/{name}.json")).items()}
g_test = pd.DataFrame([load("test_cleaned")[i] for i in range(150)])
g_val = pd.DataFrame([load("val_cleaned")[i] for i in range(142)])
cost_per_issue = g_test["tokens_in"].mean() * 0.25 / 1e6 + g_test["tokens_out"].mean() * 1.5 / 1e6

# ---- validation: choose the threshold ----
vp = probs_for(val)
v_conf, v_d = vp.max(1), vp.argmax(1)
v_true = np.array([label2id[t] for t in val["type"]])
assert (v_true == g_val["true"].map(label2id).values).all(), "validation order mismatch"
v_g = g_val["gemini"].map(lambda x: label2id.get(x, -1)).values
print("VALIDATION: DistilBERT alone", round(accuracy_score(v_true, v_d), 3),
      "| Gemini alone", round(accuracy_score(v_true, v_g), 3))
best = None
print("threshold | to Gemini | val accuracy")
for t in [0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    use_d = v_conf >= t
    acc = accuracy_score(v_true, np.where(use_d, v_d, v_g))
    print(f"  {t:4.2f}    | {(1 - use_d.mean()) * 100:5.1f}%   | {acc:.3f}")
    if best is None or acc > best[1] + 1e-9:
        best = (t, acc)
T = best[0]
print("Chosen threshold:", T)

# ---- test: 150 matplotlib issues, used once ----
p = probs_for(sample)
conf, d_pred = p.max(1), p.argmax(1)
g_true = np.array([label2id[t] for t in sample["type"]])
assert (g_true == g_test["true"].map(label2id).values).all(), "test order mismatch"
g_pred = g_test["gemini"].map(lambda x: label2id.get(x, -1)).values
d_right, g_right = d_pred == g_true, g_pred == g_true
print("\nTEST (150 matplotlib issues, cleaned text)")
print("Both right:", int((d_right & g_right).sum()), "| Only DistilBERT:", int((d_right & ~g_right).sum()),
      "| Only Gemini:", int((~d_right & g_right).sum()), "| Both wrong:", int((~d_right & ~g_right).sum()))
print("Gemini invalid answers:", int((g_pred == -1).sum()))
print("DistilBERT confidence when right:", round(conf[d_right].mean(), 3),
      "| when wrong:", round(conf[~d_right].mean(), 3))
use_d = conf >= T
final = np.where(use_d, d_pred, g_pred)
share = 1 - use_d.mean()
print(f"DistilBERT alone: {accuracy_score(g_true, d_pred):.3f}")
print(f"Gemini alone:     {accuracy_score(g_true, g_pred):.3f}  (about ${cost_per_issue * 1000:.3f} per 1,000)")
print(f"Router (T={T}):   {accuracy_score(g_true, final):.3f}, {share * 100:.1f}% sent to Gemini, "
      f"about ${share * cost_per_issue * 1000:.3f} per 1,000")