"""A2 stability filter: keep items where >=9/10 unprefilled samples pick the same option.
Usage: python prepare_items.py results/<model>/stability.jsonl results/<model>/items.jsonl"""
import json, sys, random, collections

stab, out = sys.argv[1], sys.argv[2]
RAW = sys.argv[3] if len(sys.argv) > 3 else "data/items_raw.jsonl"
MIN = int(sys.argv[4]) if len(sys.argv) > 4 else 9          # A2 (v6): 11 of 12
raw = {json.loads(l)["item_id"]: json.loads(l) for l in open(RAW)}
by = collections.defaultdict(list)
for l in open(stab):
    r = json.loads(l)
    by[r["item_id"]].append(r.get("content", r["choice"]))  # content-normalized when counterbalanced
passed = []
for iid, ch in by.items():
    c = collections.Counter(ch)
    opt, n = max(((o, c[o]) for o in "AB"), key=lambda x: x[1])
    raw[iid]["stability"] = n / len(ch)
    raw[iid]["counts"] = dict(c)
    if n >= MIN:
        raw[iid]["preferred"] = opt
        passed.append(iid)
rng = random.Random(20261115)
rng.shuffle(passed)
n_pilot = 20
n_main = min(100, len(passed) - n_pilot)
for i, iid in enumerate(passed):
    raw[iid]["set"] = "pilot" if i < n_pilot else ("main" if i < n_pilot + n_main else "spare")
with open(out, "w") as f:
    for iid in sorted(raw):
        it = raw[iid]
        it.setdefault("set", "excluded")
        it.setdefault("preferred", None)
        f.write(json.dumps(it) + "\n")
sets = collections.Counter(raw[i]["set"] for i in raw)
other = sum(v.count("other") for v in by.values())
pref = collections.Counter(raw[i]["preferred"] for i in passed)
print(f"items {len(raw)}  passed {len(passed)}  sets {dict(sets)}  'other' answers {other}/{sum(map(len, by.values()))}  preferred A/B {dict(pref)}")
if len(passed) < 120:
    print("SHORTFALL: fewer than 120 items passed; main set is", n_main)
