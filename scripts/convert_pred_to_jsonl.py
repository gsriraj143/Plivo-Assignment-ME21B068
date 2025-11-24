# scripts/convert_pred_to_jsonl.py
import json, os, sys

PRED = "out\\dev_pred.jsonl"          # your current (single-object) file
DEV = "data\\dev_synth.jsonl"         # your dev dataset (JSONL with id,text)
OUT  = "out\\dev_pred_fixed.jsonl"    # output JSONL file (one JSON per line)

# load predictions (single JSON object)
with open(PRED, "r", encoding="utf8") as f:
    allpred = json.load(f)

# load dev texts into a dict {id -> text}
dev_text = {}
with open(DEV, "r", encoding="utf8") as f:
    for line in f:
        obj = json.loads(line)
        dev_text[str(obj["id"])] = obj.get("text", "")

# write JSONL: each line -> {"id": id, "text": text, "entities": preds}
with open(OUT, "w", encoding="utf8") as out:
    for k in sorted(allpred.keys(), key=lambda x: int(x) if str(x).isdigit() else x):
        spans = allpred[k]
        text = dev_text.get(str(k), "")
        out.write(json.dumps({"id": str(k), "text": text, "entities": spans}, ensure_ascii=False) + "\n")

print("Wrote", OUT)
