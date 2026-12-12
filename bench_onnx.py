"""Compare PyTorch and ONNX: speed per issue, accuracy and agreement (445 unseen matplotlib issues)."""
import re
import time

import numpy as np
import onnxruntime as ort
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
texts = [clean(t) for t in mpl["text"]]
y = np.array([LABELS.index(t) for t in mpl["type"]])

tok = AutoTokenizer.from_pretrained("model_cleaned")
pt = AutoModelForSequenceClassification.from_pretrained("model_cleaned").eval()
opts = ort.SessionOptions()
sessions = {
    "ONNX fp32": ort.InferenceSession("onnx_model/model.onnx", opts, providers=["CPUExecutionProvider"]),
    "ONNX int8": ort.InferenceSession("onnx_model/model_int8.onnx", opts, providers=["CPUExecutionProvider"]),
}


def run_pt(t):
    e = tok(t, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        return pt(**e).logits[0].numpy()


def make_ort(sess):
    def run(t):
        e = tok(t, truncation=True, max_length=256, return_tensors="np")
        feed = {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)}
        return sess.run(None, feed)[0][0]

    return run


runners = {"PyTorch": run_pt}
for name, s in sessions.items():
    runners[name] = make_ort(s)

results = {}
for name, fn in runners.items():
    for t in texts[:5]:  # warm-up
        fn(t)
    start = time.perf_counter()
    logits = np.array([fn(t) for t in texts])
    secs = time.perf_counter() - start
    results[name] = (logits.argmax(1), secs / len(texts) * 1000)

base = results["PyTorch"][0]
print("\nmodel        ms per issue   accuracy   same answer as PyTorch")
for name, (pred, ms) in results.items():
    print("%-11s  %8.1f       %.3f      %.3f" % (name, ms, (pred == y).mean(), (pred == base).mean()))
print("\n(time includes tokenizing the text; one issue at a time on the CPU; %d issues)" % len(texts))