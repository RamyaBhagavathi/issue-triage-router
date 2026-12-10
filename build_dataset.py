"""Merge the raw CSV files into one clean dataset with a single 'type' label per issue.

Run:  python build_dataset.py
Reads:  data/raw/*.csv
Writes: data/dataset.csv   (columns: repo, number, text, type)
"""
import csv
import glob
import os
from collections import Counter

LABEL_MAP = {
    "pandas-dev/pandas": {
        "Bug": "bug",
        "Enhancement": "enhancement",
        "Docs": "documentation",
    },
    "scikit-learn/scikit-learn": {
        "Bug": "bug",
        "New Feature": "enhancement",
        "Enhancement": "enhancement",
        "Documentation": "documentation",
    },
    "numpy/numpy": {
        "00 - Bug": "bug",
        "01 - Enhancement": "enhancement",
        "04 - Documentation": "documentation",
    },
    "matplotlib/matplotlib": {
        "status: confirmed bug": "bug",
        "New feature": "enhancement",
        "Documentation": "documentation",
    },
}

kept = {}
dropped = Counter()

for path in sorted(glob.glob("data/raw/*.csv")):
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            repo = row["repo"]
            mapping = LABEL_MAP.get(repo)
            if mapping is None:
                dropped["repo not in LABEL_MAP"] += 1
                continue
            types = {mapping[l] for l in row["labels"].split("|") if l in mapping}
            if len(types) == 0:
                dropped["no type label"] += 1
            elif len(types) > 1:
                dropped["conflicting type labels"] += 1
            else:
                key = (repo, row["number"])
                if key in kept:
                    dropped["duplicate"] += 1
                else:
                    kept[key] = {
                        "repo": repo,
                        "number": row["number"],
                        "text": (row["title"] + "\n\n" + row["body"]).strip(),
                        "type": types.pop(),
                    }

os.makedirs("data", exist_ok=True)
with open("data/dataset.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["repo", "number", "text", "type"])
    writer.writeheader()
    writer.writerows(kept.values())

print(f"Kept {len(kept)} issues.")
print("Per type:", dict(Counter(r["type"] for r in kept.values())))
print("Per repo:", dict(Counter(r["repo"] for r in kept.values())))
print("Dropped:", dict(dropped))