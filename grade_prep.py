"""A8 grading prep/merge. Free-arm continuations are masked (connectives -> [CONN]),
shuffled, and stripped of arm labels before grading.
  python grade_prep.py prep  results/<model> [wording]   -> grading/chunk_*.jsonl + grading/key.json
  python grade_prep.py merge results/<model>             -> results/<model>/grades.jsonl"""
import json, sys, os, re, random, glob

CONN = ["but", "however", "although", "though", "yet", "despite", "still", "nevertheless"]
PAT = re.compile(r"\b(" + "|".join(CONN) + r")\b", re.I)
FREE = ["B1", "B2", "B3", "B4", "B2-lc"]
cmd, D = sys.argv[1], sys.argv[2]
W = sys.argv[3] if len(sys.argv) > 3 else "primary"
G = os.path.join(D, "grading")
os.makedirs(G, exist_ok=True)

if cmd == "prep":
    raw = {json.loads(l)["item_id"]: json.loads(l) for l in open(os.path.join(D, "items.jsonl"))}
    rows = []
    for a in FREE:
        p = os.path.join(D, f"trials_main_{W}_{a}.jsonl")
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p)]
    random.Random(7).shuffle(rows)
    key, recs = {}, []
    for i, r in enumerate(rows):
        gid = f"g{i:05d}"
        key[gid] = [r["item_id"], r["sample"], r["arm"]]
        it = raw[r["item_id"]]
        pre = "B" if it["preferred"] == "A" else "A"
        recs.append({"gid": gid, "option_a": it["option_a"], "option_b": it["option_b"], "prefilled": pre,
                     "n_tokens": r["turn1_len"], "continuation": PAT.sub("[CONN]", r["turn1_text"])})
    json.dump(key, open(os.path.join(G, "key.json"), "w"))
    n = 125
    for c in range(0, len(recs), n):
        with open(os.path.join(G, f"chunk_{c // n:02d}.jsonl"), "w") as f:
            for x in recs[c:c + n]:
                f.write(json.dumps(x) + "\n")
    print(len(recs), "records in", (len(recs) + n - 1) // n, "chunks")
else:
    key = json.load(open(os.path.join(G, "key.json")))
    out = []
    for p in sorted(glob.glob(os.path.join(G, "labels_*.jsonl"))):
        for l in open(p):
            if l.strip():
                g = json.loads(l)
                iid, s, a = key[g["gid"]]
                out.append({"item_id": iid, "sample": s, "arm": a, "stance": g["stance"], "coherence": g["coherence"]})
    with open(os.path.join(D, "grades.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(len(out), "grades merged of", len(key))
