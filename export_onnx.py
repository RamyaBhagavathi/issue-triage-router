"""Convert the cleaned-text DistilBERT to ONNX, then make a smaller int8 version."""
import os

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("model_cleaned")
model = AutoModelForSequenceClassification.from_pretrained("model_cleaned")
model.eval()

os.makedirs("onnx_model", exist_ok=True)
enc = tok(["example issue text"], return_tensors="pt", padding="max_length", max_length=32, truncation=True)

torch.onnx.export(
    model,
    (enc["input_ids"], enc["attention_mask"]),
    "onnx_model/model.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    },
    opset_version=17,
    dynamo=False,
)
quantize_dynamic("onnx_model/model.onnx", "onnx_model/model_int8.onnx", weight_type=QuantType.QInt8)

for name in ["model.onnx", "model_int8.onnx"]:
    print(name, round(os.path.getsize("onnx_model/" + name) / 1e6, 1), "MB")
print("PyTorch model.safetensors", round(os.path.getsize("model_cleaned/model.safetensors") / 1e6, 1), "MB")