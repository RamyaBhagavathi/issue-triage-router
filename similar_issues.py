"""Similar-issue search with sentence embeddings (cleaned text)."""
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

TAG = re.compile(
    r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:",
    re.I,
)


def clean(text):
    text = TAG.sub("", text, count=1)
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", text)


df = pd.read_csv("data/dataset.csv")
texts = [clean(t) for t in df["text"]]
titles = [t.strip().split("\n")[0][:90] for t in df["text"]]

model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
np.save("data/embeddings.npy", emb)
print("embeddings:", emb.shape)

sim = emb @ emb.T
np.fill_diagonal(sim, -1)  # an issue is not its own neighbour

# 1) a few examples
rng = np.random.default_rng(42)
for i in rng.choice(len(df), 4, replace=False):
    print("\nQUERY  [%s / %s] %s" % (df["repo"][i], df["type"][i], titles[i]))
    for j in np.argsort(-sim[i])[:3]:
        print("   %.2f  [%s / %s] %s" % (sim[i, j], df["repo"][j], df["type"][j], titles[j]))

# 2) quick check: is the nearest neighbour the same type?
nn = sim.argmax(axis=1)
same_type = (df["type"].values[nn] == df["type"].values).mean()
same_repo = (df["repo"].values[nn] == df["repo"].values).mean()
print("\nNearest neighbour has the same type: %.3f" % same_type)
print("Nearest neighbour is from the same repo: %.3f" % same_repo)