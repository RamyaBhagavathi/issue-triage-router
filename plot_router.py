"""Draw accuracy versus share of issues sent to Gemini (cleaned text, 150 matplotlib issues)."""
import json
import re
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

df = pd.read_csv("data/dataset.csv")
unseen = df[df["repo"] == "matplotlib/matplotlib"].reset_index(drop=True)
labels = sorted(df["type"].unique())
label2id = {l: i for i, l in enumerate(labels)}

tag = re.compile(r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:", re.I)
def strip_all(t):
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", tag.sub("", t, count=1))

sample = pd.concat([unseen[unseen["type"] == t].sample(50, random_state=42)
                    for t in sorted(unseen["type"].unique())]).reset_index(drop=True)

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("model_cleaned")
model.eval()

texts = [strip_all(t) for t in sample["text"]]
enc = tok(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
out = []
with torch.no_grad():
    for i in range(0, len(texts), 32):
        lg = model(input_ids=enc["input_ids"][i:i + 32], attention_mask=enc["attention_mask"][i:i + 32]).logits
        out.append(torch.softmax(lg, dim=-1))
p = torch.cat(out).numpy()
conf, d_pred = p.max(1), p.argmax(1)

res = json.load(open("data/test_cleaned.json"))
g = pd.DataFrame([res[str(i)] for i in range(150)])
y = np.array([label2id[t] for t in sample["type"]])
assert (y == g["true"].map(label2id).values).all(), "order mismatch"
g_pred = g["gemini"].map(lambda x: label2id.get(x, -1)).values
cost_per_issue = g["tokens_in"].mean() * 0.25 / 1e6 + g["tokens_out"].mean() * 1.5 / 1e6

shares, accs = [], []
for t in list(np.arange(0, 1.0, 0.02)) + [0.99, 0.995, 1.01]:
    use_d = conf >= t
    shares.append((1 - use_d.mean()) * 100)
    accs.append(accuracy_score(y, np.where(use_d, d_pred, g_pred)))
order = np.argsort(shares)
shares, accs = np.array(shares)[order], np.array(accs)[order]

d_acc, g_acc = accuracy_score(y, d_pred), accuracy_score(y, g_pred)
T = 0.8
use_d = conf >= T
r_share, r_acc = (1 - use_d.mean()) * 100, accuracy_score(y, np.where(use_d, d_pred, g_pred))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(shares, accs, color="#4C6EF5", marker="o", markersize=3, label="Router at different thresholds")
ax.scatter([0], [d_acc], color="#2B8A3E", s=80, zorder=3, label=f"DistilBERT alone ({d_acc:.3f})")
ax.scatter([100], [g_acc], color="#E8590C", s=80, zorder=3, label=f"Gemini alone ({g_acc:.3f})")
ax.scatter([r_share], [r_acc], color="black", s=90, marker="*", zorder=4,
           label=f"Chosen: threshold {T} ({r_acc:.3f}, {r_share:.0f}% to Gemini)")
ax.set_xlabel(f"Share of issues sent to Gemini (%)   [100% = about ${cost_per_issue * 1000:.2f} per 1,000 issues]")
ax.set_ylabel("Accuracy")
ax.set_title("Router: accuracy vs share sent to Gemini\n150 matplotlib issues, tags and headings removed")
ax.grid(alpha=0.3)
ax.legend(loc="lower right", fontsize=8)
fig.text(0.01, 0.01, "Curve drawn on the test issues for illustration; the threshold itself was chosen on a separate validation set.",
         fontsize=7, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("router_curve.png", dpi=150)
print("saved router_curve.png")
print("DistilBERT", round(d_acc, 3), "| Gemini", round(g_acc, 3), "| chosen router", round(r_acc, 3), f"({r_share:.1f}% to Gemini)")