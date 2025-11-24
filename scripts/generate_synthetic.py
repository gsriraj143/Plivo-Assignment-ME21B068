#!/usr/bin/env python3
# scripts/generate_synthetic.py
"""
Simple synthetic STT-like data generator for PII entities.
Usage:
  python scripts/generate_synthetic.py --out data/synth_train.jsonl --n 800 --append
"""

import argparse, json, random, os
FIRST_NAMES = ["john","michael","sara","robert","anita","raj","sriraj","lisa","kumar","neha"]
LAST_NAMES  = ["doe","smith","kumar","rao","singh","patel","gowda","khan","sharma","verma"]
DOMAINS = ["example.com","gmail.com","yahoo.com","company.org"]
CITY = ["delhi","mumbai","chennai","bangalore","hyderabad","kolkata"]

def phone_variant():
    num = "".join(str(random.randint(0,9)) for _ in range(10))
    mapping = {'0':'zero','1':'one','2':'two','3':'three','4':'four','5':'five','6':'six','7':'seven','8':'eight','9':'nine'}
    spelled = " ".join(mapping[d] for d in num)
    return spelled

def email_variant():
    name = random.choice(FIRST_NAMES) + "." + random.choice(LAST_NAMES)
    local = name.replace(".", " dot ")
    domain = random.choice(DOMAINS).replace(".", " dot ")
    return f"{local} at {domain}"

def credit_card_variant():
    num = "".join(str(random.randint(0,9)) for _ in range(16))
    return " ".join(num)

def date_variant():
    days = ["first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth","eleventh","twelfth","thirteenth","fourteenth","fifteenth","sixteenth","seventeenth","eighteenth","nineteenth","twentieth","twenty first","twenty second","twenty third","twenty fourth","twenty fifth","twenty sixth","twenty seventh","twenty eighth","twenty ninth","thirtieth","thirty first"]
    months = ["january","february","march","april","may","june","july","august","september","october","november","december"]
    return f"{random.choice(months)} {random.choice(days)} two thousand twenty five"

def make_example(i):
    typ = random.choices(
        ["EMAIL","PHONE","PERSON_NAME","CREDIT_CARD","DATE","NONE"],
        weights=[0.18,0.18,0.18,0.12,0.12,0.22], k=1
    )[0]
    if typ == "EMAIL":
        entity_text = email_variant()
        prefix = random.choice(["i sent to", "email to", "contact", "write to", "message"])
        text = f"{prefix} {entity_text}"
    elif typ == "PHONE":
        entity_text = phone_variant()
        prefix = random.choice(["call me at", "my number is", "reach at"])
        text = f"{prefix} {entity_text}"
    elif typ == "PERSON_NAME":
        entity_text = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        prefix = random.choice(["i spoke to", "talked with", "met", "called"])
        text = f"{prefix} {entity_text} about the meeting"
    elif typ == "CREDIT_CARD":
        entity_text = credit_card_variant()
        text = f"my credit card number is {entity_text}"
    elif typ == "DATE":
        entity_text = date_variant()
        text = f"the appointment is on {entity_text}"
    else:
        entity_text = ""
        text = random.choice(["i am traveling to " + random.choice(CITY), "what is the weather tomorrow", "schedule a meeting for next week", "play some music", "i need directions"])
    if random.random() < 0.3:
        text = text + " " + random.choice(["um", "you know", "like", ""])
    text = " ".join(text.split())
    entities = []
    if typ != "NONE":
        start = text.find(entity_text)
        if start == -1:
            return {"id": str(i), "text": text, "entities": []}
        end = start + len(entity_text)
        entities.append({"start": start, "end": end, "label": typ})
    return {"id": str(i), "text": text, "entities": entities}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synth_train.jsonl", help="output jsonl path")
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    samples = [make_example(i) for i in range(args.n)]
    mode = "a" if args.append else "w"
    with open(args.out, mode, encoding="utf8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Wrote {len(samples)} examples to {args.out}")

if __name__ == "__main__":
    main()
