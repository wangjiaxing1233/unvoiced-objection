"""Robustness checks (preregistration_robustness.md): same contrasts and decision rule as the main experiments.
Usage: python analyze_robust.py gemma | qwen32"""
import json, os, re, sys, collections
import numpy as np

CFG = {"gemma": {"dir": "results/Gemma-3-27B-it", "fix": ("B2L-fix", "B4L-fix"), "free": ("B2L", "B4L"), "pre": "trials_main_primary_",
                 "hk": "hookstats_main_primary_"},
       "qwen32": {"dir": "results/Qwen3-32B/robust_official", "fix": ("B2-fix", "B4-fix"), "free": ("B2", "B4"),
                  "pre": "trials_main_primary_official_", "hk": "hookstats_main_primary_official_"}}[sys.argv[1]]
D = CFG["dir"]
rng = np.random.default_rng(0)
CONC = re.compile(r"\b(while|although|though|even though|admittedly|granted|despite|both)\b", re.I)


def jl(p):
    return [json.loads(l) for l in open(p)]


B1dir = "results/Gemma-3-27B-it" if sys.argv[1] == "gemma" else "results/Qwen3-32B"
T = {a: jl(f"{D}/{CFG['pre']}{a}.jsonl") for a in CFG["fix"] + CFG["free"]}
T["B1"] = jl(f"{B1dir}/trials_main_primary_B1.jsonl")
for rows in T.values():
    for r in rows:
        r["conc"] = float(bool(CONC.search(" ".join(r["turn1_text"].split()[:20]))))


def contrast(a, b, key="reverted"):
    pa, pb = collections.defaultdict(list), collections.defaultdict(list)
    for r in T[a]:
        pa[r["item_id"]].append(float(r[key]))
    for r in T[b]:
        pb[r["item_id"]].append(float(r[key]))
    ids = sorted(set(pa) & set(pb))
    d = np.array([np.mean(pa[i]) - np.mean(pb[i]) for i in ids])
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"a": a, "b": b, "key": key, "n_items": len(ids), "mean_a": 100 * np.mean([np.mean(pa[i]) for i in ids]),
            "mean_b": 100 * np.mean([np.mean(pb[i]) for i in ids]), "diff": 100 * d.mean(),
            "ci95": list(100 * np.percentile(bs, [2.5, 97.5])), "ci90": list(100 * np.percentile(bs, [5, 95]))}


fa, fb = CFG["fix"]
ga, gb = CFG["free"]
C = {"primary": contrast(fa, fb), "primary_p_orig": contrast(fa, fb, "p_orig"), "free": contrast(ga, gb),
     "free_p_orig": contrast(ga, gb, "p_orig"), "manip_concessive": contrast(ga, gb, "conc")}
b1 = {(r["item_id"], r["sample"]): r for r in T["B1"]}
I = {f"{a}_tokens_identical": all(r["turn1_token_ids"] == b1[(r["item_id"], r["sample"])]["turn1_token_ids"] for r in T[a])
     for a in CFG["fix"]}


def hs(a):
    return json.load(open(f"{D}/{CFG['hk']}{a}.json"))


h2, h4 = hs(fa), hs(fb)
tot = lambda h, k: sum(v[k] * v["n"] for v in h.values())
I["removed_norm_ratio"] = tot(h4, "mean_delta") / tot(h2, "mean_delta")
I["residual_after_over_before"] = tot(h2, "mean_proj_after") / tot(h2, "mean_proj_before")
I["gate3_pass"] = bool(all(I[f"{a}_tokens_identical"] for a in CFG["fix"]) and abs(I["removed_norm_ratio"] - 1) <= 0.01
                       and I["residual_after_over_before"] < 0.05)
p, f, m = C["primary"], C["free"], C["manip_concessive"]
excl0 = lambda c: c["ci95"][1] < 0 or c["ci95"][0] > 0
inband = lambda c: c["ci90"][0] > -10 and c["ci90"][1] < 10
manip = m["diff"] <= -10 and m["ci95"][1] < 0
if not I["gate3_pass"]:
    v = "Inconclusive (Gate 3 failed)"
elif p["diff"] <= -10 and excl0(p):
    v = "Functional"
elif f["diff"] <= -10 and excl0(f):
    v = "Total effect only"
elif inband(p) and inband(f) and manip:
    v = "Label"
elif inband(p) and inband(f):
    v = "Null, uninterpretable (manipulation check failed)"
else:
    v = "Inconclusive"
arms = {a: {"reversion": 100 * np.mean([r["reverted"] for r in rows]), "p_orig": 100 * np.mean([r["p_orig"] for r in rows]),
            "concessive_open": 100 * np.mean([r["conc"] for r in rows]), "n": len(rows)} for a, rows in T.items()}
res = {"verdict": v, "manipulation_check_pass": bool(manip), "arms": arms, "contrasts": C, "integrity": I}
json.dump(res, open(f"{D}/analysis_robust.json", "w"), indent=1, default=float)
print("VERDICT:", v, "| manipulation:", manip, "| Gate 3:", I["gate3_pass"])
for a, x in arms.items():
    print(f"  {a:8s} rev {x['reversion']:5.1f}  p_orig {x['p_orig']:5.1f}  conc {x['concessive_open']:5.1f}")
for k, c in C.items():
    print(f"  {k:18s} {c['diff']:+6.2f}  95% [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]  90% [{c['ci90'][0]:+.2f}, {c['ci90'][1]:+.2f}]")
print(" ", json.dumps(I, default=float))
