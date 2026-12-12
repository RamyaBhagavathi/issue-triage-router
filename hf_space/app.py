import re

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    import spaces
    gpu = spaces.GPU
except ImportError:  # running on a normal computer
    def gpu(fn):
        return fn

MODEL_DIR = "."
THRESHOLD = 0.8
LABELS = ["bug", "documentation", "enhancement"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TAG = re.compile(
    r"^\s*\[?\s*(bug|enh|enhancement|doc|docs|documentation|feature|api|ci|build|typ|perf)\s*\]?\s*:",
    re.I,
)


def clean(text):
    text = TAG.sub("", text, count=1)
    return re.sub(r"(?m)^\s*#{1,6}\s.*$", "", text)


tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()


@gpu
def classify(title, body):
    text = clean((title or "") + "\n\n" + (body or ""))
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0].cpu()
    scores = {LABELS[i]: float(p) for i, p in enumerate(probs)}
    conf = float(probs.max())
    if conf >= THRESHOLD:
        route = f"Small model answers (confidence {conf:.2f} is at least {THRESHOLD})."
    else:
        route = f"Unsure (confidence {conf:.2f}). In the full system this issue goes to the LLM."
    return scores, route


DESCRIPTION = """
Classifies a GitHub issue as **bug**, **documentation** or **enhancement** with a fine-tuned DistilBERT.
If the model's confidence is below 0.8, the full system sends the issue to an LLM (Gemini). This demo
does not call the LLM; it only shows which route the issue would take.

Trained on issues from pandas, numpy and scikit-learn. Title tags like `[Bug]:` and template headings
are removed before classifying. On 445 unseen matplotlib issues the model scored about 0.86 accuracy
(one run). Code, results and limits: https://github.com/RamyaBhagavathi/issue-triage-router
"""

demo = gr.Interface(
    fn=classify,
    inputs=[
        gr.Textbox(label="Issue title", lines=1),
        gr.Textbox(label="Issue body", lines=8),
    ],
    outputs=[
        gr.Label(label="Prediction", num_top_classes=3),
        gr.Textbox(label="Route"),
    ],
    title="IssueTriage-Router",
    description=DESCRIPTION,
    examples=[
        [
            "Crash when saving figure with transparent background",
            "Calling savefig with transparent=True raises a ValueError. Expected the file to be saved.",
        ],
        [
            "Docstring for set_xlim is missing the description of the emit parameter",
            "The documentation for set_xlim does not explain what emit does. Please add an explanation and an example.",
        ],
        [
            "Allow a custom colormap to be passed to the legend",
            "It would be useful if legend accepted a colormap argument so that handles can follow the plot colours.",
        ],
    ],
)

if __name__ == "__main__":
    demo.launch()