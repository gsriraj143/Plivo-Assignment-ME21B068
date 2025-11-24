import json, os

inp = "out/dev_pred_post.jsonl"
out = "out/dev_pred_post_single.json"

d = {}

with open(inp, "r", encoding="utf8") as f:
    for line in f:
        if not line.strip():
            continue
        obj = json.loads(line)
        id_ = str(obj["id"])
        entities = obj.get("post_preds") or obj.get("entities") or []
        d[id_] = entities

with open(out, "w", encoding="utf8") as f:
    json.dump(d, f)

print("Wrote:", out, "with", len(d), "items")
