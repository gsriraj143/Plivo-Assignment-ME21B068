#!/usr/bin/env python3
# scripts/postprocess_preds.py
import json, re, sys, os, argparse

EMAIL_RE = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")
PHONE_RE = re.compile(r"^\d{7,15}$")         # allow 7-15 digits (adjust as needed)
CARD_RE  = re.compile(r"^\d{13,19}$")        # typical card lengths
# Optional: strong name check (letters + spaces)
NAME_RE  = re.compile(r"^[A-Za-z\s\.\-']{2,80}$")

def normalize_stt(text: str) -> str:
    t = text.lower()
    # common STT words to symbols
    t = re.sub(r"\s+dot\s+", ".", t)
    t = re.sub(r"\s+at\s+", "@", t)
    t = re.sub(r"\s+dash\s+", "-", t)
    t = re.sub(r"\s+underscore\s+", "_", t)
    # collapse repeated spaces
    t = re.sub(r"\s+", " ", t).strip()
    # remove spaces between digits if too many digits
    def collapse_digit_spaces(m):
        return m.group(0).replace(" ", "")
    t = re.sub(r"(?:\d ?){6,}", collapse_digit_spaces, t)  # collapse digit groups >=6 long
    # also remove spaces inside continuous digit words such as "four two three" -> stays as words; we won't convert words->digits automatically
    return t

def confirm_entity(label, raw_text):
    norm = normalize_stt(raw_text)
    # try secondary heuristics: if norm still contains letters for a numeric label, reject
    if label == "EMAIL":
        return EMAIL_RE.match(norm) is not None, norm
    if label == "PHONE":
        # strip non-digits then test
        digits = re.sub(r"\D", "", norm)
        return PHONE_RE.match(digits) is not None, digits
    if label == "CREDIT_CARD":
        digits = re.sub(r"\D", "", norm)
        return CARD_RE.match(digits) is not None, digits
    if label == "PERSON_NAME":
        # keep if name-like (letters/spaces), but be conservative: require a space (first + last)
        ok = NAME_RE.match(norm) is not None and (" " in norm)
        return ok, norm
    if label == "DATE":
        # accept loosely — will keep as-is
        return True, norm
    # default: keep
    return True, norm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="out/dev_pred.jsonl")
    ap.add_argument("--gold", default=None, help="(optional) gold file, used to compute simple stats")
    ap.add_argument("--out", default="out/dev_pred_post.jsonl")
    args = ap.parse_args()

    if not os.path.exists(args.pred):
        print("Pred file not found:", args.pred); sys.exit(1)

    kept = 0
    total = 0
    out_f = open(args.out, "w", encoding="utf8")
    with open(args.pred, encoding="utf8") as f:
        for line in f:
            total += 1
            obj = json.loads(line)
            text = obj.get("text", "")
            # assume predictions are in obj["predictions"] or obj["entities"] or obj["pred_entities"]
            # normalize to any of these possible keys
            pred_list = None
            for k in ("predictions","entities","pred_entities","pred_spans"):
                if k in obj:
                    pred_list = obj[k]; break
            if pred_list is None:
                # legacy: maybe single 'labels' per token -> skip
                out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                continue

            new_preds = []
            for p in pred_list:
                # p expected to be dict with start,end,label (and maybe score)
                start = p.get("start"); end = p.get("end"); label = p.get("label")
                if start is None or end is None or label is None:
                    continue
                span_text = text[start:end]
                ok, norm = confirm_entity(label, span_text)
                if ok:
                    # keep, but update the text to normalized if we want
                    new_p = dict(p)
                    new_p["raw_text"] = span_text
                    new_p["norm_text"] = norm
                    new_preds.append(new_p)
            obj["post_preds"] = new_preds
            kept += len(new_preds)
            out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    out_f.close()
    print("Processed", total, "examples. Kept", kept, "entities in post_preds. Wrote to", args.out)

if __name__ == "__main__":
    main()
