"""List unseen matplotlib issues where the model is very sure but disagrees with the label."""
import re
import urllib.parse

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TAG = re.compile(
    r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:",
    re.I,
)


def clean(text):
    text = TAG.sub("", text, count=1)
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", text)


LABELS = ["bug", "documentation", "enhancement"]
df = pd.read_csv("data/dataset.csv")
mpl = df[df["repo"] == "matplotlib/matplotlib"].reset_index(drop=True)

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("model_cleaned")
model.eval()

texts = [clean(t) for t in mpl["text"]]
enc = tok(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
probs = []
with torch.no_grad():
    for i in range(0, len(texts), 32):
        lg = model(input_ids=enc["input_ids"][i:i + 32], attention_mask=enc["attention_mask"][i:i + 32]).logits
        probs.append(torch.softmax(lg, dim=-1))
probs = torch.cat(probs)
conf, pred = probs.max(dim=1)

rows = []
for i in range(len(mpl)):
    guess = LABELS[int(pred[i])]
    if float(conf[i]) >= 0.9 and guess != mpl["type"][i]:
        rows.append((float(conf[i]), i, guess))
rows.sort(reverse=True)

out = []
for n, (c, i, guess) in enumerate(rows, 1):
    title = mpl["text"][i].strip().split("\n")[0]
    body = " ".join(texts[i].split())[:450]
    url = "https://github.com/matplotlib/matplotlib/issues?q=" + urllib.parse.quote(title)
    out.append(
        f"#{n}  LABEL: {mpl['type'][i]}   MODEL SAYS: {guess} ({c:.2f})\n"
        f"TITLE: {title}\nTEXT: {body}\nLINK: {url}\n"
    )
with open("data/label_check.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print(len(rows), "issues written to data/label_check.txt")