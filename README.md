# IssueTriage-Router

Classifies GitHub issues as **bug**, **enhancement** or **documentation**, and
measures when a small fine-tuned model is enough and when an LLM is needed.

**Live demo:** https://huggingface.co/spaces/RamyaBhagavathi/issue-triage-router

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

## Results on the original text
| Model | Same repos (355) | Unseen matplotlib (445) |
|---|---|---|
| TF-IDF + logistic regression | 0.924 | 0.856 |
| DistilBERT (3 epochs, 27 s on a T4 GPU) | 0.944 | 0.951 |

On 150 matplotlib issues (50 per type):

| | Accuracy | Time per issue | Cost per 1,000 issues |
|---|---|---|---|
| Gemini 3.1 Flash-Lite (prompted) | 0.947 | 2.85 s | about $0.11 |
| DistilBERT | 0.953 | about 0.12 s on a laptop CPU (see the ONNX section) | no per-call fee |
| Router (threshold 0.8, chosen on a separate validation set) | 0.960 | 4% of issues sent to Gemini | about $0.004 |

On the original text the router matches either model's accuracy at about 4% of the LLM cost.
Its 0.7-point gain over DistilBERT alone is one issue out of 150 and is not statistically meaningful.

## Shortcut check
Many issues have a tag in the title (`[Bug]:`, `ENH:`, `DOC:`) and template headings in the
body, which give away the type. Tags appear in 91-95% of pandas, numpy and matplotlib issues
and 12% of scikit-learn issues. With the tag and headings removed, TF-IDF accuracy falls
(held-out repo, original vs cleaned): matplotlib 0.852 to 0.744, numpy 0.873 to 0.801,
pandas 0.894 to 0.864, scikit-learn 0.879 to 0.809.

## Results with tags and headings removed
DistilBERT retrained on the cleaned text, unseen matplotlib (445 issues): **0.802** on a GPU run and
**0.856** on a CPU run (same code and data, different hardware and batch order). Same-repo test:
0.851 and 0.873. So one run is only accurate to a few points. Both runs are above the cleaned
TF-IDF baseline (0.744).

On 150 matplotlib issues with tags and headings removed (CPU-trained DistilBERT):

| | Accuracy | Sent to Gemini | Cost per 1,000 issues |
|---|---|---|---|
| DistilBERT | 0.827 | 0% | no per-call fee |
| Gemini 3.1 Flash-Lite | 0.873 | 100% | about $0.106 |
| Router (threshold 0.8, chosen on validation) | 0.860 | 24% | about $0.025 |

Without the shortcuts the LLM is ahead of the small model (16 issues only Gemini got right vs 9
only DistilBERT got right, which is suggestive, not significant), and the router recovers part of
the gap with about a quarter of the LLM calls and about a quarter of the cost.

![Router accuracy vs share sent to Gemini](router_curve.png)

*Curve drawn on the 150 test issues for illustration; the starred threshold was chosen on a
separate validation set. Differences of one or two issues (0.7 points each) are noise.*

## Calibration check
Does "90% sure" really mean right 90% of the time? I checked this for the cleaned-text DistilBERT on all 445 unseen matplotlib issues.

![Calibration](calibration.png)

| Model confidence | Issues | Actual accuracy |
|---|---|---|
| 0.70 - 0.80 | 47 | 0.745 |
| 0.80 - 0.90 | 63 | 0.857 |
| 0.90 - 0.95 | 70 | 0.929 |
| 0.95 - 1.00 | 214 | 0.935 |

Expected calibration error is 0.039 (0 is perfect). Between 0.70 and 0.95 confidence matches real accuracy well. The top group is slightly overconfident (about 98% confidence, 93.5% accuracy). Groups below 0.6 have only 10 and 20 issues, so they are too small to read much into. This is one model from one training run.

## Similar-issue search
Finds earlier issues that look like a new one, to help spot duplicates. Each issue is turned into
384 numbers with the sentence-transformers model `all-MiniLM-L6-v2` (used as it is, not tuned), and
issues are compared by cosine similarity. Tags and template headings are removed first.

Test: 82 issues that maintainers closed as duplicates (51 from pandas, 31 from matplotlib), collected
with the GitHub API from the "Duplicate Report" and "status: duplicate" labels. The original issue is
found from "duplicate of #N" style comments. For each duplicate, the finder searches the other issues
of the same repository (927 for pandas, 470 for matplotlib) and we check where the real original ranks.

| | Original in top 1 | Top 5 | Top 10 |
|---|---|---|---|
| Sentence embeddings | 0.51 | 0.83 | 0.85 |
| TF-IDF keyword matching | 0.29 | 0.59 | 0.66 |

Limits: only 82 pairs, so the top-5 score could be off by about 8 points either way. The search pools
are small; real repositories have many thousands of issues, so scores there would be lower. The original
issue is picked automatically from comments, so some pairs are probably wrong (a spot check of six pairs
found one that looked wrong). numpy and scikit-learn use different labels and are not included.

## ONNX export and int8 quantization
The cleaned-text DistilBERT was exported to ONNX and quantized to int8 (`export_onnx.py`), then compared with
the PyTorch model on the 445 unseen matplotlib issues (`bench_onnx.py`). One issue at a time on a laptop CPU;
time includes tokenizing.

| Model | File size | ms per issue | Accuracy | Same answer as PyTorch |
|---|---|---|---|---|
| PyTorch | 268 MB | 121 | 0.856 | - |
| ONNX fp32 | 268 MB | 140 | 0.856 | 100% |
| ONNX int8 | 67 MB | 84 | 0.872 | 95.5% |

int8 is 4 times smaller and about 1.4 times faster, and its accuracy is the same within noise (7 issues
out of 445, in both directions). It does change the answer on 20 of the 445 issues. ONNX fp32 was not faster
than PyTorch on this laptop; I did not tune thread or graph settings. The API and demo still use the PyTorch model.

## Error analysis and label check
On the original text, the 4 matplotlib issues that both models got wrong were all labelled
documentation but read as bugs or feature requests.

To see how much label noise there is, I listed the 19 unseen matplotlib issues where the cleaned-text
model was at least 90% sure but disagreed with the label, and read each one (title and first lines,
not how the issue was resolved):
- 2 labels look wrong (for example an "[ENH]" request for a colorbar size labelled documentation).
- 8 are borderline, mostly because documentation and enhancement overlap ("add an example to the
  gallery", "consider adding llms.txt"), so either label could be defended.
- 9 labels look right and the model was wrong.

The model's clearest weakness: 10 of the 19 are issues labelled documentation that it called
enhancement. Documentation requests that start with "add ..." read like feature requests to it.
So label noise exists but is small, and most confident errors are model errors. This is one
person's reading of 19 issues, not a full audit.

## Limitations
- One training run per setting; test sets are 150 to 445 issues, and scores vary by several
  points between runs.
- Test sets are balanced; real issue streams contain far more bugs.
- matplotlib labels only confirmed bugs.
- Gemini cost uses the public paid price; DistilBERT hosting is not free.
- Confidence is well calibrated in the middle range but slightly overconfident at the top.
- The Gemini prompt is basic (no examples).

## Run
```
python collect_issues.py <owner/repo> <max_issues> [label]
python build_dataset.py
python baseline_tfidf.py
python train_cleaned.py      # trains on cleaned text on the CPU, about 45 minutes
python router_cleaned.py     # router test with saved Gemini answers
python plot_router.py        # draws the chart above
python calibration.py        # confidence vs real accuracy
python similar_issues.py     # embeds the issues and shows nearest neighbours
python collect_duplicates.py # collects maintainer-labelled duplicate pairs (needs GITHUB_TOKEN)
python evaluate_duplicates.py # measures how often the real original is in the top results
python export_onnx.py        # exports the model to ONNX and int8
python bench_onnx.py         # compares PyTorch and ONNX speed and accuracy
uvicorn api:app              # needs a trained model folder, see below
```
The trained models (about 250 MB each) and the dataset are not in this repository.

## API and Docker

The cleaned-text DistilBERT model is served with FastAPI. Before classifying, the API removes title tags (like `[Bug]:`) and template headings, the same cleaning used in training.

**Run locally**

```
uvicorn api:app
```

Then open http://127.0.0.1:8000/docs, click `POST /classify`, then **Try it out**, and send:

```json
{
  "title": "Docstring for set_xlim is missing the description of the emit parameter",
  "body": "The documentation for set_xlim does not explain what emit does."
}
```

Example response:

```json
{
  "label": "documentation",
  "confidence": 0.9907,
  "scores": {"bug": 0.005, "documentation": 0.9907, "enhancement": 0.0043},
  "route": "small_model"
}
```

`route` is `small_model` when the confidence is at least 0.8 (the threshold chosen on the validation set) and `needs_llm` otherwise. The API only reports the route. It does not call Gemini itself, so the caller sends `needs_llm` issues to the LLM. Change the threshold with the `THRESHOLD` environment variable.

**Run with Docker**

```
docker build -t issue-triage-router .
docker run --rm -p 8000:8000 issue-triage-router
```

The image uses CPU-only PyTorch. The model files (about 250 MB) are not stored in this repository. To rebuild the model, run `python train_cleaned.py` (about 43 minutes on a laptop CPU), which creates the `model_cleaned/` folder. After that, copy the tokenizer into it with:

```
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('distilbert-base-uncased').save_pretrained('model_cleaned')"
```

**Speed:** about 0.12 seconds per issue on a laptop CPU (average over 445 matplotlib issues, one at a time, including tokenizing). An int8 ONNX version is faster, see the ONNX section.

## Status
Done: data, baseline, fine-tuning, LLM comparison, router, shortcut check, cleaned-text results,
chart, calibration check, API and Docker serving the cleaned-text model, hosted demo,
similar-issue search with a duplicate-pair test, ONNX int8 export.
Next: add the similar-issue search to the demo.