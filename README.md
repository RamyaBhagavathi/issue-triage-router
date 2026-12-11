# IssueTriage-Router

Classifies GitHub issues as **bug**, **enhancement** or **documentation**, and
measures when a small fine-tuned model is enough and when an LLM is needed.

Compared on accuracy, speed and cost:
- TF-IDF + logistic regression (baseline)
- DistilBERT fine-tuned on the issues (small model)
- Gemini 3.1 Flash-Lite with a prompt (LLM)
- A confidence router: the small model answers when it is sure, the LLM only when it is not

## Data
2,220 issues from four public repositories (pandas, numpy, scikit-learn, matplotlib),
collected with the official GitHub API. Only title, body and label are kept. No usernames,
email-like text removed. Balanced on purpose: bug 746, enhancement 745, documentation 729.
Labels from each project are mapped to the three types; issues with no type label or
conflicting type labels (about 1.3%) are dropped.

Evaluation: train on pandas, numpy and scikit-learn; test on a random 20% of those
and on matplotlib, a repository the model never saw.

## Results (original text)
| Model | Same repos (355) | Unseen matplotlib (445) |
|---|---|---|
| TF-IDF + logistic regression | 0.924 | 0.856 |
| DistilBERT (3 epochs, 27 s on a T4 GPU) | 0.944 | 0.951 |

On 150 matplotlib issues (50 per type):

| | Accuracy | Time per issue | Cost per 1,000 issues |
|---|---|---|---|
| Gemini 3.1 Flash-Lite (prompted) | 0.947 | 2.85 s | about $0.11 |
| DistilBERT | 0.953 | 0.029 s on a laptop CPU | no per-call fee |
| Router (threshold 0.8, chosen on a separate validation set) | 0.960 | 4% of issues sent to Gemini | about $0.004 |

The router matches either model's accuracy at about 4% of the LLM cost. Its 0.7-point gain
over DistilBERT alone is one issue out of 150 and is not statistically meaningful.

## Shortcut check
Many issues have a tag in the title (`[Bug]:`, `ENH:`, `DOC:`) and template headings in the
body, which give away the type. Tags appear in 91-95% of pandas, numpy and matplotlib issues
and 12% of scikit-learn issues. With the tag and headings removed, TF-IDF accuracy falls
(held-out repo, original vs cleaned): matplotlib 0.852 to 0.744, numpy 0.873 to 0.801,
pandas 0.894 to 0.864, scikit-learn 0.879 to 0.809.
DistilBERT retrained on the cleaned text reached 0.802 on matplotlib (0.851 on same repos),
about 6 points above cleaned TF-IDF.

**Cleaned-text Gemini and router results: in progress.**

## Error analysis
On the original text, the 4 matplotlib issues that both models got wrong were all labelled
documentation but read as bugs or feature requests, which suggests label noise.

## Limitations
- One training run, one seed; test sets are 150 to 445 issues.
- Test sets are balanced; real issue streams contain far more bugs.
- matplotlib labels only confirmed bugs.
- Gemini cost uses the public paid price; DistilBERT hosting is not free.
- Confidence can be high and still wrong.

## Run
```
python collect_issues.py <owner/repo> <max_issues> [label]
python build_dataset.py
python baseline_tfidf.py
uvicorn api:app
```
The API needs the trained model folder (about 250 MB), which is not in this repository.

## API
`POST /classify` with `{"title": "...", "body": "..."}` returns the label, confidence,
scores and a route (`small_model` or `needs_llm`).

## Status
Done: data, baseline, fine-tuning, LLM comparison, router, shortcut check, API, Dockerfile.
In progress: cleaned-text router results, hosted demo.