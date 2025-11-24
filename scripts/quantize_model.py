# scripts/quantize_model.py
import torch
from transformers import AutoModelForTokenClassification
import sys, os

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "out\\model_distilbert"
OUT_DIR = MODEL_DIR + "_quant"

print("Loading model from", MODEL_DIR)
m = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
m_quant = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
os.makedirs(OUT_DIR, exist_ok=True)
m_quant.save_pretrained(OUT_DIR)
print("Saved quantized model to", OUT_DIR)
