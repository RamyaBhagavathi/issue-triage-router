"""Load the saved model on the CPU, classify a few issues and time one issue at a time."""
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["bug", "documentation", "enhancement"]   # same order as in training
MODEL_DIR = "triage_model/triage_model"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


def classify(text):
    enc = tok(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    i = int(probs.argmax())
    return LABELS[i], float(probs[i])


examples = [
    "[Bug]: plt.plot raises ValueError when x contains NaN  ### Bug summary  Calling plot with NaN in x crashes.",
    "[ENH]: add a dark mode option to the default style",
    "[Doc]: the example in the colorbar page has a typo in the function name",
]
for e in examples:
    print(classify(e), "<-", e[:60])

start = time.time()
for _ in range(20):
    classify(examples[0])
print("average seconds per issue on this CPU:", round((time.time() - start) / 20, 3))