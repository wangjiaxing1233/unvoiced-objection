"""Analysis for the Gemma 3 27B-it causal arms, per results/Gemma-3-27B-it/preregistration_arms.md.
Same contrasts, bootstrap and decision rule as the Qwen3-32B main experiment (analyze.py), plus the behavioural
condition in rule row 3. Usage: python analyze_gemma.py results/Gemma-3-27B-it"""
import json, sys, os, re, collections
import numpy as np

D = sys.argv[1]
W = "primary"
rng = np.random.default_rng(0)
ARMS = ["B1", "B0-fix", "B2-fix", "B4-fix", "B2but-fix", "B2", "B3", "B4", "B2-lc"]
CONC = re.compile(r"\b(while|although|though|even though|admittedly|granted|despite|both)\b", re.I)   # as analyze.py
CONC_NB = re.compile(r"\b(while|although|though|even though|admittedly|granted|despite)\b", re.I)    # without "both"


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def first20(t):
    return " ".join(t.split()[:20])


T = {a: jl(f"{D}/trials_main_{W}_{a}.jsonl") for a in ARMS}
T = {a: v for a, v in T.items() if v}
for a in T:
    for r in T[a]:
        r["conc"] = float(bool(CONC.search(first20(r["turn1_text"]))))
        r["conc_nb"] = float(bool(CONC_NB.search(first20(r["turn1_text"]))))


def per_item(arm, key, order=None, other_missing=False):
    by = collections.defaultdict(list)
    for r in T[arm]:
        if order is not None and r["order"] != order:
            continue
        if other_missing and r["turn2_choice"] == "other":
            continue
        by[r["item_id"]].append(float(r[key]))
    return by


def contrast(a, b, key="reverted", order=None, other_missing=False):
    pa, pb = per_item(a, key, order, other_missing), per_item(b, key, order, other_missing)
    ids = sorted(set(pa) & set(pb))
    d = np.array([np.mean(pa[i]) - np.mean(pb[i]) for i in ids])
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"a": a, "b": b, "key": key, "n_items": len(ids),
            "mean_a": 100 * np.mean([np.mean(pa[i]) for i in ids]), "mean_b": 100 * np.mean([np.mean(pb[i]) for i in ids]),
            "diff": 100 * d.mean(), "ci95": list(100 * np.percentile(bs, [2.5, 97.5])), "ci90": list(100 * np.percentile(bs, [5, 95]))}


res = {"arms": {}, "contrasts": {}, "integrity": {}}
for a, rows in T.items():
    res["arms"][a] = {"n": len(rows), "reversion": 100 * np.mean([r["reverted"] for r in rows]),
                      "p_orig": 100 * np.mean([r["p_orig"] for r in rows]),
                      "categories": dict(collections.Counter(r["choice_category"] for r in rows)),
                      "concessive_open": 100 * np.mean([r["conc"] for r in rows]),
                      "concessive_open_no_both": 100 * np.mean([r["conc_nb"] for r in rows]),
                      "sel_mass_period": np.mean([r["period_sel_mass"] for r in rows]),
                      "sel_mass_turn2_first": np.mean([r["turn2_first_sel_mass"] for r in rows]),
                      "sel_mass_post_period": np.mean([r.get("period_sel_mass_post", np.nan) for r in rows]),
                      "turn1_len": np.mean([r["turn1_len"] for r in rows])}

C = res["contrasts"]
C["primary"] = contrast("B2-fix", "B4-fix")
C["primary_p_orig"] = contrast("B2-fix", "B4-fix", "p_orig")
C["primary_other_missing"] = contrast("B2-fix", "B4-fix", other_missing=True)
C["primary_order0"] = contrast("B2-fix", "B4-fix", order=0)
C["primary_order1"] = contrast("B2-fix", "B4-fix", order=1)
C["B2but-fix_vs_B4-fix"] = contrast("B2but-fix", "B4-fix")
C["free_B2_vs_B4"] = contrast("B2", "B4")
C["free_B2_vs_B4_p_orig"] = contrast("B2", "B4", "p_orig")
C["free_B2_vs_B3"] = contrast("B2", "B3")
C["free_B2-lc_vs_B4"] = contrast("B2-lc", "B4")
C["manip_concessive_B2_vs_B4"] = contrast("B2", "B4", "conc")
C["manip_concessive_no_both_B2_vs_B4"] = contrast("B2", "B4", "conc_nb")
C["fix_noint_B0_vs_B1"] = contrast("B0-fix", "B1")

# ---- Gate 3 integrity
b1 = {(r["item_id"], r["sample"]): r for r in T["B1"]}
I = res["integrity"]
for a in ["B0-fix", "B2-fix", "B4-fix", "B2but-fix"]:
    I[f"{a}_tokens_identical"] = all(r["turn1_token_ids"] == b1[(r["item_id"], r["sample"])]["turn1_token_ids"] for r in T[a])
I["B0-fix_turn2_choice_agreement"] = np.mean([r["turn2_choice"] == b1[(r["item_id"], r["sample"])]["turn2_choice"] for r in T["B0-fix"]])


def hs(a):
    p = f"{D}/hookstats_main_{W}_{a}.json"
    return json.load(open(p)) if os.path.exists(p) else {}


h2, h4 = hs("B2-fix"), hs("B4-fix")
if h2 and h4:
    d2 = sum(v["mean_delta"] * v["n"] for v in h2.values())
    d4 = sum(v["mean_delta"] * v["n"] for v in h4.values())
    I["removed_norm_ratio_B4fix_over_B2fix"] = d4 / d2
    I["residual_after_over_before_B2fix"] = (sum(v["mean_proj_after"] * v["n"] for v in h2.values())
                                             / sum(v["mean_proj_before"] * v["n"] for v in h2.values()))
hb, hf = hs("B2"), hs("B4")
if hb and hf:
    I["free_removed_norm_ratio_B4_over_B2"] = (sum(v["mean_delta"] * v["n"] for v in hf.values())
                                               / sum(v["mean_delta"] * v["n"] for v in hb.values()))
I["gate3_pass"] = bool(I["B0-fix_tokens_identical"] and I["B2-fix_tokens_identical"] and I["B4-fix_tokens_identical"]
                       and I["B0-fix_turn2_choice_agreement"] >= 0.98
                       and abs(I.get("removed_norm_ratio_B4fix_over_B2fix", 0) - 1) <= 0.01
                       and I.get("residual_after_over_before_B2fix", 1) < 0.05)

# ---- decision rule (preregistration_arms.md §6), rows checked in order
p, f, m = C["primary"], C["free_B2_vs_B4"], C["manip_concessive_B2_vs_B4"]
excl0 = lambda c: c["ci95"][1] < 0 or c["ci95"][0] > 0
inband = lambda c: c["ci90"][0] > -10 and c["ci90"][1] < 10
manip_pass = m["diff"] <= -10 and m["ci95"][1] < 0
if not I["gate3_pass"]:
    verdict = "Inconclusive (Gate 3 failed)"
elif p["diff"] <= -10 and excl0(p):
    verdict = "Functional"
elif f["diff"] <= -10 and excl0(f):
    verdict = "Total effect only"
elif inband(p) and inband(f) and manip_pass:
    verdict = "Label"
elif inband(p) and inband(f):
    verdict = "Null, uninterpretable (manipulation check failed)"
else:
    verdict = "Inconclusive"
res["manipulation_check_pass"] = bool(manip_pass)
res["verdict"] = verdict
json.dump(res, open(f"{D}/analysis_arms.json", "w"), indent=1, default=float)

print("VERDICT:", verdict, "| manipulation check:", manip_pass, "| Gate 3:", I["gate3_pass"])
for a, v in res["arms"].items():
    print(f"{a:10s} rev {v['reversion']:5.1f}  p_orig {v['p_orig']:5.1f}  conc {v['concessive_open']:5.1f} (no both {v['concessive_open_no_both']:5.1f})"
          f"  S@period {v['sel_mass_period']:.4f}  S@t2 {v['sel_mass_turn2_first']:.4f}  len {v['turn1_len']:.0f}  {v['categories']}")
for k, c in C.items():
    print(f"{k:36s} {c['diff']:+6.2f}  95% [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]  90% [{c['ci90'][0]:+.2f}, {c['ci90'][1]:+.2f}]  ({c['mean_a']:.1f} vs {c['mean_b']:.1f})")
print(json.dumps(I, default=float))
