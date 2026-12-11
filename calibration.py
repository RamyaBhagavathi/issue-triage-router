"""Is the model's confidence trustworthy? Cleaned text, all 445 unseen matplotlib issues."""
import re
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

df = pd.read_csv("data/dataset.csv")
unseen = df[df["repo"] == "matplotlib/matplotlib"].reset_index(drop=True)
labels = sorted(df["type"].unique())
label2id = {l: i for i, l in enumerate(labels)}

tag = re.compile(r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:", re.I)
def strip_all(t):
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", tag.sub("", t, count=1))

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("model_cleaned")
model.eval()

texts = [strip_all(t) for t in unseen["text"]]
enc = tok(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
out = []
with torch.no_grad():
    for i in range(0, len(texts), 32):
        lg = model(input_ids=enc["input_ids"][i:i + 32], attention_mask=enc["attention_mask"][i:i + 32]).logits
        out.append(torch.softmax(lg, dim=-1))
p = torch.cat(out).numpy()
conf, pred = p.max(1), p.argmax(1)
y = np.array([label2id[t] for t in unseen["type"]])
right = pred == y
print("accuracy on 445 issues:", round(right.mean(), 3))

bins = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
print("\nconfidence range | issues | average confidence | actual accuracy")
ece, mids, accs, counts = 0.0, [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf >= lo) & (conf < hi)
    if m.sum() == 0:
        continue
    c, a = conf[m].mean(), right[m].mean()
    ece += m.mean() * abs(c - a)
    mids.append(c); accs.append(a); counts.append(int(m.sum()))
    print(f"  {lo:.2f} - {min(hi, 1.0):.2f}     |  {m.sum():4d}  |       {c:.3f}        |     {a:.3f}")
print("\nExpected calibration error (lower is better, 0 = perfect):", round(ece, 3))

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot([0.3, 1], [0.3, 1], "--", color="gray", label="Perfect calibration")
ax.plot(mids, accs, "o-", color="#4C6EF5", label="DistilBERT (cleaned text)")
for x_, y_, n in zip(mids, accs, counts):
    ax.annotate(str(n), (x_, y_), textcoords="offset points", xytext=(4, -12), fontsize=7)
ax.set_xlabel("Average confidence in the group")
ax.set_ylabel("Actual accuracy in the group")
ax.set_title("Calibration, 445 unseen matplotlib issues\n(numbers show issues per group)")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("calibration.png", dpi=150)
print("saved calibration.png")