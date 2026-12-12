"""Collect issues that maintainers closed as duplicates, with the issue they point to."""
import json
import os
import re
import time

import requests
from dotenv import load_dotenv

load_dotenv()
HEAD = {
    "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
    "Accept": "application/vnd.github+json",
}
API = "https://api.github.com"
MAX_PER_REPO = 60

TARGETS = {
    "pandas-dev/pandas": ["Duplicate Report"],
    "numpy/numpy": ["33 - Duplicate"],
    "scikit-learn/scikit-learn": ["Duplicate"],
    "matplotlib/matplotlib": ["status: duplicate", "Duplicate"],
}


def get(url, **params):
    r = None
    for _ in range(3):
        r = requests.get(url, headers=HEAD, params=params, timeout=30)
        if r.status_code == 403 and r.headers.get("X-RateLimit-Remaining") == "0":
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait = max(reset - int(time.time()), 5)
            print("  rate limit reached, waiting", wait, "seconds")
            time.sleep(wait + 1)
            continue
        time.sleep(0.4)
        return r
    return r


def find_original(repo, n):
    """Look in the comments for 'duplicate of #123' style references."""
    r = get(f"{API}/repos/{repo}/issues/{n}/comments", per_page=30)
    if r.status_code != 200:
        return None
    ref = re.compile(r"github\.com/" + re.escape(repo) + r"/issues/(\d+)|#(\d+)")
    for c in r.json():
        body = c.get("body") or ""
        if re.search(r"dup", body, re.I):
            for a, b in ref.findall(body):
                num = int(a or b)
                if num != n:
                    return num
    return None


def fetch_issue(repo, n):
    r = get(f"{API}/repos/{repo}/issues/{n}")
    if r.status_code != 200:
        return None
    d = r.json()
    if "pull_request" in d:
        return None
    return d


def text_of(d):
    return ((d.get("title") or "") + "\n\n" + (d.get("body") or ""))[:4000]


pairs = []
for repo, labels in TARGETS.items():
    for label in labels:
        q = f'repo:{repo} is:issue label:"{label}"'
        r = get(f"{API}/search/issues", q=q, per_page=MAX_PER_REPO)
        if r.status_code != 200:
            print(repo, label, "-> search failed", r.status_code)
            continue
        items = r.json().get("items", [])
        print(f"{repo}  label '{label}': {len(items)} issues found")
        found = 0
        for it in items:
            n = it["number"]
            m = find_original(repo, n)
            if m is None:
                continue
            orig = fetch_issue(repo, m)
            if orig is None:
                continue
            pairs.append(
                {
                    "repo": repo,
                    "dup_number": n,
                    "dup_text": text_of(it),
                    "orig_number": m,
                    "orig_text": text_of(orig),
                }
            )
            found += 1
        print(f"   -> {found} usable pairs")

os.makedirs("data", exist_ok=True)
with open("data/duplicates.json", "w", encoding="utf-8") as f:
    json.dump(pairs, f)
print("\nTotal usable duplicate pairs:", len(pairs))