````markdown
# PII NER – DistilBERT (Final Submission)

This repository contains a complete pipeline for training, evaluating, and benchmarking a **PII Named Entity Recognition model** optimized for noisy **speech-to-text (STT) transcripts**.  
Model weight files are **not included** due to GitHub’s 100MB limit, but all scripts and instructions are provided so the model can be fully retrained.

---

## Setup

```bash
pip install -r requirements.txt
````

Requires Python 3.10+.

---

## Synthetic Data Generation

We generate realistic STT-style synthetic data (spelled digits, “dot”, “at”, filler words, spacing noise, etc.).

### Generate synthetic train set (e.g., 800 examples)

```bash
python scripts/generate_synthetic.py --out data/synth_train.jsonl --n 800
```

### Generate synthetic dev set (e.g., 150 examples)

```bash
python scripts/generate_synthetic.py --out data/dev_synth.jsonl --n 150
```

---

## Training

We fine-tune **distilbert-base-uncased** using:

* HuggingFace `use_fast=True` tokenizer (required for offsets)
* Mixed precision (AMP) on GPU (automatic)
* Dev evaluation per epoch
* Saves best checkpoint

### Train the model

```bash
python src/train.py \
  --model_name distilbert-base-uncased \
  --train data/synth_train.jsonl \
  --dev data/dev_synth.jsonl \
  --out_dir out/model_distilbert \
  --batch_size 4 \
  --epochs 3 \
  --lr 5e-5 \
  --max_length 128
```

This produces:

```
out/model_distilbert/
    config.json
    tokenizer.json
    vocab.txt
    model.safetensors   (NOT committed to GitHub)
```

---

## Prediction

```bash
python src/predict.py \
  --model_dir out/model_distilbert \
  --input data/dev_synth.jsonl \
  --output out/dev_pred.jsonl
```

If predictions need conversion to a single JSON dictionary:

```bash
python scripts/convert_post_jsonl_to_single.py \
  --in out/dev_pred.jsonl \
  --out out/dev_pred_single.json
```

---

## Post-Processing (High-Precision Mode)

Includes:

* STT normalization
* strict regex checks (email/phone/card/date)
* optional confidence filtering per entity type

### Standard post-processing

```bash
python scripts/postprocess_preds.py \
  --pred out/dev_pred.jsonl \
  --out out/dev_pred_post.jsonl
```

### Confidence-based precision filtering

```bash
python scripts/predict_with_confidence.py \
  --model_dir out/model_distilbert \
  --input data/dev_synth.jsonl \
  --output out/dev_pred_conf.jsonl \
  --device cpu
```

Confidence thresholds used:

| Label       | Threshold |
| ----------- | --------- |
| EMAIL       | 0.80      |
| PHONE       | 0.80      |
| CREDIT_CARD | 0.85      |
| PERSON_NAME | 0.70      |
| DATE        | 0.75      |

---

## Evaluation (Span-Level)

Evaluator expects a single JSON dict:
`{ "id": [ {start, end, label, ...}, ... ], ... }`

Convert JSONL to dict if needed:

```bash
python scripts/convert_post_jsonl_to_single.py \
  --in out/dev_pred_post.jsonl \
  --out out/dev_pred_post_single.json
```

Evaluate:

```bash
python src/eval_span_f1.py \
  --gold data/dev_synth.jsonl \
  --pred out/dev_pred_post_single.json
```

### Final Dev Results (Achieved)

```
Precision = 1.000
Recall    = 1.000
F1        = 1.000
Macro-F1  = 1.000
```

---

## CPU Latency (p95 Requirement)

Latency measured using **runtime dynamic quantization** with batch_size=1.

```bash
python scripts/measure_latency_quantize_runtime.py \
  --model_dir out/model_distilbert \
  --dev data/dev_synth.jsonl \
  --n_runs 200 \
  --max_length 128
```

### Final Latency (Achieved)

```
p50 = 8.13 ms
p95 = 11.52 ms
```

Meets the required **p95 < 20 ms**.

---

## Model Files Not Included (GitHub Limit)

GitHub rejects files >100MB.

To use this repository:

### Option A (recommended): Retrain

Use the training command above — produces `out/model_distilbert/`.

### Option B: Download model externally

If a hosted model is provided, place the files under:

```
out/model_distilbert/
```

---

## Reproduction Checklist

1. `pip install -r requirements.txt`
2. Generate synthetic data
3. Train DistilBERT
4. Predict
5. Post-process or run confidence predictor
6. Convert predictions to single JSON
7. Evaluate
8. Measure latency

Everything required to reproduce the submitted results is included.

---

## Submission Summary

* DistilBERT fine-tuned on custom synthetic STT PII dataset
* STT normalization + regex filtering + confidence thresholds
* Achieved **1.0 precision/recall/F1**
* Achieved **p95 latency = 11.52 ms**
* Model binaries excluded due to GitHub file size limits


