"""Does the finder put the real original issue in the top results?"""
import json
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

TAG = re.compile(
    r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:",
    re.I,
)


def clean(text):
    text = TAG.sub("", text, count=1)
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", text)


def key(text):
    return clean(text).strip().split("\n")[0].strip().lower()


pairs = json.load(open("data/duplicates.json", encoding="utf-8"))
df = pd.read_csv("data/dataset.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")


def ranks_for(repo):
    P = [p for p in pairs if p["repo"] == repo]
    docs = {}
    for t in df.loc[df["repo"] == repo, "text"]:
        docs.setdefault(key(t), clean(t))
    for p in P:
        docs.setdefault(key(p["orig_text"]), clean(p["orig_text"]))
    keys = list(docs.keys())
    texts = [docs[k] for k in keys]
    where = {k: i for i, k in enumerate(keys)}

    queries, true_idx, self_idx = [], [], []
    for p in P:
        ko, kd = key(p["orig_text"]), key(p["dup_text"])
        if ko == kd:
            continue
        queries.append(clean(p["dup_text"]))
        true_idx.append(where[ko])
        self_idx.append(where.get(kd, -1))

    emb_p = model.encode(texts, batch_size=32, normalize_embeddings=True)
    emb_q = model.encode(queries, batch_size=32, normalize_embeddings=True)
    sims_emb = emb_q @ emb_p.T

    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
    Xp = vec.fit_transform(texts)
    sims_tfidf = (vec.transform(queries) @ Xp.T).toarray()

    out = {}
    for name, S in [("embeddings", sims_emb), ("tfidf", sims_tfidf)]:
        S = S.copy()
        ranks = []
        for i in range(len(queries)):
            if self_idx[i] >= 0:
                S[i, self_idx[i]] = -9  # the query issue is not its own answer
            ranks.append(1 + int((S[i] > S[i, true_idx[i]]).sum()))
        out[name] = np.array(ranks)
    return out, len(texts)


all_r = {"embeddings": [], "tfidf": []}
for repo in ["pandas-dev/pandas", "matplotlib/matplotlib"]:
    out, n = ranks_for(repo)
    nq = len(out["embeddings"])
    print(f"\n{repo}: {nq} duplicate pairs, {n} issues to search (chance of top-5 is about {5 / n:.3f})")
    for name, r in out.items():
        all_r[name].extend(r)
        print("  %-11s top-1 %.2f   top-5 %.2f   top-10 %.2f" % (name, (r <= 1).mean(), (r <= 5).mean(), (r <= 10).mean()))

print("\nAll pairs together:")
for name, r in all_r.items():
    r = np.array(r)
    print("  %-11s top-1 %.2f   top-5 %.2f   top-10 %.2f   (%d pairs)" % (name, (r <= 1).mean(), (r <= 5).mean(), (r <= 10).mean(), len(r)))

print("\nSample pairs (duplicate -> original):")
for p in pairs[:3] + pairs[-3:]:
    print("  [%s] #%d: %s" % (p["repo"].split("/")[0], p["dup_number"], p["dup_text"].split("\n")[0][:80]))
    print("          -> #%d: %s" % (p["orig_number"], p["orig_text"].split("\n")[0][:80]))