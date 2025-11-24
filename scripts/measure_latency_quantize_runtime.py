# scripts/measure_latency_quantize_runtime.py
import argparse, json, time, statistics
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from tqdm import trange

def load_texts(dev_path, max_examples=200):
    texts = []
    with open(dev_path, encoding="utf8") as f:
        for i,line in enumerate(f):
            if max_examples and i>=max_examples: break
            obj = json.loads(line)
            texts.append(obj.get("text",""))
    return texts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out/model_distilbert")
    ap.add_argument("--dev", default="data/dev_synth.jsonl")
    ap.add_argument("--n_runs", type=int, default=200)
    ap.add_argument("--max_examples", type=int, default=200)
    ap.add_argument("--max_length", type=int, default=128)
    args = ap.parse_args()

    print("Loading tokenizer and model (CPU)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to("cpu")
    model.eval()

    print("Applying dynamic quantization (in-memory)...")
    q_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    q_model.to("cpu")
    q_model.eval()

    # load a reasonable set of texts to sample from
    texts = load_texts(args.dev, max_examples=args.max_examples)
    if not texts:
        texts = ["this is a test"] * 10

    # warmup
    print("Warmup (5 iters)...")
    for _ in range(5):
        t = texts[_ % len(texts)]
        enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=args.max_length)
        with torch.no_grad():
            _ = q_model(**{k:v for k,v in enc.items()})

    # timed runs
    print(f"Running {args.n_runs} inference runs (batch_size=1)...")
    latencies = []
    for i in trange(args.n_runs):
        text = texts[i % len(texts)]
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)
        start = time.perf_counter()
        with torch.no_grad():
            _ = q_model(**{k:v for k,v in enc.items()})
        end = time.perf_counter()
        latencies.append((end-start)*1000.0)  # ms

    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(len(latencies)*0.95)-1] if len(latencies)>1 else latencies[-1]
    print(f"Runs: {len(latencies)} | p50 = {p50:.2f} ms | p95 = {p95:.2f} ms")
    print(f"min {min(latencies):.2f} ms | max {max(latencies):.2f} ms | mean {statistics.mean(latencies):.2f} ms")

if __name__ == "__main__":
    main()
