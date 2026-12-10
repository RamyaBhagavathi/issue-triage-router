"""Collect issues from ONE public GitHub repository using the official GitHub API.

Usage:
    python collect_issues.py <owner/repo> <max_issues> [label]
Examples:
    python collect_issues.py pandas-dev/pandas 100
    python collect_issues.py pandas-dev/pandas 300 Bug

Saves data/raw/<repo>.csv with these columns only:
    repo, number, title, body, labels
No usernames or other personal fields are saved, and email-like text is removed.
"""
import csv
import os
import re
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("GITHUB_TOKEN")  # optional for a tiny test, needed for bigger pulls
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
MAX_BODY_CHARS = 4000


def clean(text):
    text = text or ""
    text = EMAIL_RE.sub("[email removed]", text)
    return text[:MAX_BODY_CHARS]


def params_for(page, label):
    params = {"state": "all", "per_page": 100, "page": page}
    if label:
        params["labels"] = label  # only issues that carry this label
    return params


def fetch_issues(repo, max_issues, label=None):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"

    rows, page = [], 1
    while len(rows) < max_issues:
        resp = requests.get(
            f"https://api.github.com/repos/{repo}/issues",
            headers=headers,
            params=params_for(page, label),
            timeout=30,
        )
        if resp.status_code in (403, 429):
            remaining = resp.headers.get("X-RateLimit-Remaining")
            reset = resp.headers.get("X-RateLimit-Reset")
            print(f"GitHub refused the request: status {resp.status_code}.")
            print(f"Rate limit remaining={remaining}, reset={reset}")
            print("Message:", resp.text[:300])
            print("Check your GITHUB_TOKEN in .env, or wait and try again later.")
            break
        resp.raise_for_status()
        items = resp.json()
        if not items:
            break
        for item in items:
            if "pull_request" in item:  # the issues endpoint also returns pull requests; skip them
                continue
            rows.append({
                "repo": repo,
                "number": item["number"],
                "title": clean(item.get("title")),
                "body": clean(item.get("body")),
                "labels": "|".join(label_["name"] for label_ in item.get("labels", [])),
            })
            if len(rows) >= max_issues:
                break
        page += 1
        time.sleep(0.5)  # be polite to the API
    return rows


def main():
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(1)
    repo, max_issues = sys.argv[1], int(sys.argv[2])
    label = sys.argv[3] if len(sys.argv) == 4 else None
    rows = fetch_issues(repo, max_issues, label)

    os.makedirs("data/raw", exist_ok=True)
    suffix = "__label_" + re.sub(r"[^A-Za-z0-9]+", "_", label) if label else ""
    out_path = os.path.join("data", "raw", repo.replace("/", "__") + suffix + ".csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["repo", "number", "title", "body", "labels"])
        writer.writeheader()
        writer.writerows(rows)

    with_labels = sum(1 for r in rows if r["labels"])
    print(f"Saved {len(rows)} issues to {out_path} ({with_labels} have at least one label).")


if __name__ == "__main__":
    main()