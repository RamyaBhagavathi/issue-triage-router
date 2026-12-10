import csv
import glob
from collections import Counter, defaultdict

counts = defaultdict(Counter)
for path in glob.glob("data/raw/*.csv"):
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for label in row["labels"].split("|"):
                if label:
                    counts[row["repo"]][label] += 1

for repo, counter in counts.items():
    print(f"\n=== {repo} ===")
    for label, n in counter.most_common(15):
        print(f"{n:4d}  {label}")