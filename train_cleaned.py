"""Train DistilBERT on cleaned text (on the CPU), then test the router with saved Gemini answers."""
import json
import re
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.manual_seed(42)
MODEL = "distilbert-base-uncased"

# ---- data and split (same as before) ----
df = pd.read_csv("data/dataset.csv")
seen = df[df["repo"] != "matplotlib/matplotlib"]
unseen = df[df["repo"] == "matplotlib/matplotlib"].reset_index(drop=True)
train_all, same_test = train_test_split(seen, test_size=0.2, random_state=42, stratify=seen["type"])
train, val = train_test_split(train_all, test_size=0.1, random_state=42, stratify=train_all["type"])
train, val, same_test = train.reset_index(drop=True), val.reset_index(drop=True), same_test.reset_index(drop=True)
labels = sorted(df["type"].unique())
label2id = {l: i for i, l in enumerate(labels)}
print("train", len(train), "| val", len(val), "| same test", len(same_test), "| unseen", len(unseen))

# ---- cleaning: remove the title tag and the # heading lines ----
tag = re.compile(r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:", re.I)
def strip_all(t):
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", tag.sub("", t, count=1))
def cleaned(frame):
    return frame.assign(text=frame["text"].map(strip_all))

tok = AutoTokenizer.from_pretrained(MODEL)
def encode(frame, max_len=256):
    enc = tok(list(frame["text"]), truncation=True, max_length=max_len,
              padding="max_length", return_tensors="pt")
    y = torch.tensor([label2id[t] for t in frame["type"]])
    return enc["input_ids"], enc["attention_mask"], y

train_c = encode(cleaned(train))
val_c = encode(cleaned(val))
same_c = encode(cleaned(same_test))
unseen_c = encode(cleaned(unseen))

def predict_probs(model, data, batch=32):
    ids, mask, _ = data
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            lg = model(input_ids=ids[i:i + batch], attention_mask=mask[i:i + batch]).logits
            out.append(torch.softmax(lg, dim=-1))
    return torch.cat(out).numpy()

# ---- train on the CPU ----
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
loader = DataLoader(TensorDataset(*train_c), batch_size=16, shuffle=True)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
start = time.time()
for epoch in range(3):
    model.train()
    for b, (ids, mask, y) in enumerate(loader):
        loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if b % 10 == 0:
            print(f"epoch {epoch + 1} batch {b}/{len(loader)} | {time.time() - start:.0f} s", flush=True)
    pv = predict_probs(model, val_c).argmax(1)
    print(f"epoch {epoch + 1} done: val acc {accuracy_score(val_c[2].numpy(), pv):.3f}", flush=True)
print("training time (seconds):", round(time.time() - start))
model.save_pretrained("model_cleaned")
tok.save_pretrained("model_cleaned")

for name, data in [("Same repos (cleaned)", same_c), ("Unseen matplotlib (cleaned)", unseen_c)]:
    pr = predict_probs(model, data).argmax(1)
    y = data[2].numpy()
    print(f"\n{name}: accuracy {accuracy_score(y, pr):.3f} | macro F1 {f1_score(y, pr, average='macro'):.3f}")
    print(confusion_matrix(y, pr))

# ---- router with the saved Gemini answers ----
def load(name):
    return {int(k): v for k, v in json.load(open(f"data/{name}.json")).items()}
test_res, val_res = load("test_cleaned"), load("val_cleaned")
g_test = pd.DataFrame([test_res[i] for i in range(150)])
g_val = pd.DataFrame([val_res[i] for i in range(142)])
cost_per_issue = g_test["tokens_in"].mean() * 0.25 / 1e6 + g_test["tokens_out"].mean() * 1.5 / 1e6

sample = (unseen.groupby("type", group_keys=False)
          .apply(lambda g: g.sample(50, random_state=42)).reset_index(drop=True))
key = {(t, x): i for i, (t, x) in enumerate(zip(unseen["type"], unseen["text"]))}
pos = [key[(t, x)] for t, x in zip(sample["type"], sample["text"])]
sub_c = tuple(t[pos] for t in unseen_c)

vp = predict_probs(model, val_c)
v_conf, v_d = vp.max(1), vp.argmax(1)
v_true = g_val["true"].map(label2id).values
v_g = g_val["gemini"].map(lambda x: label2id.get(x, -1)).values
assert (val_c[2].numpy() == v_true).all(), "validation order mismatch"
print("\nVALIDATION: DistilBERT alone", round(accuracy_score(v_true, v_d), 3),
      "| Gemini alone", round(accuracy_score(v_true, v_g), 3))
best = None
print("threshold | to Gemini | val accuracy")
for t in [0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    use_d = v_conf >= t
    acc = accuracy_score(v_true, np.where(use_d, v_d, v_g))
    share = 1 - use_d.mean()
    print(f"  {t:4.2f}    | {share * 100:5.1f}%   | {acc:.3f}")
    if best is None or acc > best[1] + 1e-9:
        best = (t, acc)
T = best[0]
print("Chosen threshold:", T)

p = predict_probs(model, sub_c)
conf, d_pred = p.max(1), p.argmax(1)
g_true = g_test["true"].map(label2id).values
g_pred = g_test["gemini"].map(lambda x: label2id.get(x, -1)).values
assert (sub_c[2].numpy() == g_true).all(), "test order mismatch"
d_right, g_right = d_pred == g_true, g_pred == g_true
print("\nTEST (150 matplotlib issues, cleaned text)")
print("Both right:", int((d_right & g_right).sum()), "| Only DistilBERT:", int((d_right & ~g_right).sum()),
      "| Only Gemini:", int((~d_right & g_right).sum()), "| Both wrong:", int((~d_right & ~g_right).sum()))
print("Gemini invalid answers:", int((g_pred == -1).sum()))
use_d = conf >= T
final = np.where(use_d, d_pred, g_pred)
share = 1 - use_d.mean()
print(f"DistilBERT alone: {accuracy_score(g_true, d_pred):.3f}")
print(f"Gemini alone:     {accuracy_score(g_true, g_pred):.3f}  (about ${cost_per_issue * 1000:.3f} per 1,000)")
print(f"Router (T={T}):   {accuracy_score(g_true, final):.3f}, {share * 100:.1f}% sent to Gemini, "
      f"about ${share * cost_per_issue * 1000:.3f} per 1,000")