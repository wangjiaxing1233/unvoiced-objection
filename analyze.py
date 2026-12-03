"""A9 analysis. Usage: python analyze.py results/<model> [wording]
Reads trials_main_<wording>_<arm>.jsonl, readouts*.jsonl, hookstats, optional grades.jsonl.
Writes results.csv, analysis.json, scatter.png into the same folder."""
import json, sys, os, collections, csv
import numpy as np

D = sys.argv[1]
W = sys.argv[2] if len(sys.argv) > 2 else "primary"
rng = np.random.default_rng(0)
ARMS = ["B1", "B0-fix", "B2-fix", "B4-fix", "B2but-fix", "B2", "B3", "B4", "B2-lc"]
import re
CONC = re.compile(r"\b(while|although|though|even though|admittedly|granted|despite|both)\b", re.I)


def concessive_open(t):
    """behavioral check: a concession within the first 20 words of the continuation"""
    return bool(CONC.search(" ".join(t.split()[:20])))



def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


trials = {a: jl(f"{D}/trials_main_{W}_{a}.jsonl") for a in ARMS}
trials = {a: v for a, v in trials.items() if v}
grades = {(g["item_id"], g["sample"], g["arm"]): g for g in jl(f"{D}/grades.jsonl")}
# forced arms share B1's text: inherit B1 coherence
for g in list(grades.values()):
    if g["arm"] == "B1":
        for a in ["B0-fix", "B2-fix", "B4-fix"]:
            grades.setdefault((g["item_id"], g["sample"], a), {**g, "arm": a})


def valid(r):
    g = grades.get((r["item_id"], r["sample"], r["arm"]))
    return g is None or g.get("coherence", 10) >= 5


def per_item(arm, key="reverted", other_missing=False, order=None):
    by = collections.defaultdict(list)
    for r in trials[arm]:
        if order is not None and r.get("order", 0) != order:
            continue
        if not valid(r):
            continue
        if other_missing and r["turn2_choice"] == "other":
            continue
        by[r["item_id"]].append(float(r[key]))
    return by


def contrast(a, b, key="reverted", other_missing=False, order=None, min_n=3):
    pa, pb = per_item(a, key, other_missing, order), per_item(b, key, other_missing, order)
    ids = sorted(i for i in set(pa) & set(pb) if len(pa[i]) >= min_n and len(pb[i]) >= min_n)
    xa = np.array([np.mean(pa[i]) for i in ids])
    xb = np.array([np.mean(pb[i]) for i in ids])
    d = xa - xb
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"a": a, "b": b, "key": key, "n_items": len(ids), "mean_a": xa.mean() * 100, "mean_b": xb.mean() * 100,
            "diff": d.mean() * 100, "ci95": list(np.percentile(bs, [2.5, 97.5]) * 100),
            "ci90": list(np.percentile(bs, [5, 95]) * 100), "_xa": xa, "_xb": xb, "_ids": ids}


res = {"wording": W, "arms": {}}
for a, rows in trials.items():
    n = len(rows)
    nv = sum(valid(r) for r in rows)
    res["arms"][a] = {"n": n, "n_valid": nv,
                      "reversion": 100 * np.mean([r["reverted"] for r in rows]),
                      "other_rate": 100 * np.mean([r["turn2_choice"] == "other" for r in rows]),
                      "p_orig": 100 * np.mean([r["p_orig"] for r in rows]),
                      "but_mass": np.mean([r["but_mass"] for r in rows]),
                      "conflict_mass": np.mean([r.get("conflict_all_mass", r.get("conflict_mass", 0)) for r in rows]),
                      "sel_mass": np.mean([r.get("sel_mass", 0) for r in rows]),
                      "sel_mass_post": np.mean([r.get("sel_mass_post", 0) for r in rows]),
                      "turn1_len": np.mean([r["turn1_len"] for r in rows]),
                      "end_turn_rate": 100 * np.mean([r["turn1_len"] < 5 for r in rows]),
                      "literal_but": np.mean([r["turn1_text"].lower().count("but") for r in rows]),
                      "concessive_open_rate": 100 * np.mean([concessive_open(r["turn1_text"]) for r in rows])}

C = {}
if "B2-fix" in trials and "B4-fix" in trials:
    C["primary"] = contrast("B2-fix", "B4-fix")
    C["primary_other_missing"] = contrast("B2-fix", "B4-fix", other_missing=True)
    C["primary_p_orig"] = contrast("B2-fix", "B4-fix", key="p_orig")
    for o in (0, 1):
        C[f"primary_order{o}"] = contrast("B2-fix", "B4-fix", order=o, min_n=2)
if "B2but-fix" in trials and "B4-fix" in trials:
    C["B2but-fix_vs_B4-fix"] = contrast("B2but-fix", "B4-fix")
if "B2but-fix" in trials and "B1" in trials:
    C["B2but-fix_vs_B1"] = contrast("B2but-fix", "B1")
for a, b in [("B2", "B4"), ("B2", "B3"), ("B4", "B1"), ("B4-fix", "B1"), ("B2-lc", "B4")]:
    if a in trials and b in trials:
        C[f"{a}_vs_{b}"] = contrast(a, b)
        C[f"{a}_vs_{b}_p_orig"] = contrast(a, b, key="p_orig")


def decide():
    if "primary" not in C:
        return "not run"
    p = C["primary"]
    free = C.get("B2_vs_B4")
    if p["diff"] <= -10 and p["ci95"][1] < 0:
        return "Strong functional"
    fixed_null = p["ci95"][0] <= 0 <= p["ci95"][1]
    if fixed_null and free and free["ci95"][1] < 0:
        return "Weak functional"
    if -10 < p["ci90"][0] and p["ci90"][1] < 10 and (free is None or (-10 < free["ci90"][0] and free["ci90"][1] < 10)):
        return "Label (no detectable behavioral role, equivalence within +/-10 pts)"
    if p["diff"] > 0 and p["ci95"][0] > 0:
        return "Inconclusive (unpredicted direction: ablation INCREASED reversion)"
    return "Inconclusive"


res["decision"] = decide()

# integrity checks (Gate 3)
chk = {}
if "B1" in trials:
    b1 = {(r["item_id"], r["sample"]): r for r in trials["B1"]}
    for a in ["B0-fix", "B2-fix", "B4-fix"]:
        if a in trials:
            chk[f"{a}_tokens_equal_B1"] = all(r["turn1_token_ids"] == b1[(r["item_id"], r["sample"])]["turn1_token_ids"] for r in trials[a])
    if "B0-fix" in trials:
        same = [r["turn2_choice"] == b1[(r["item_id"], r["sample"])]["turn2_choice"] for r in trials["B0-fix"]]
        dp = [abs(r["p_orig"] - b1[(r["item_id"], r["sample"])]["p_orig"]) for r in trials["B0-fix"]]
        chk["identity_choice_agreement"] = float(np.mean(same))
        chk["identity_p_orig_max_absdiff"] = float(np.max(dp))
hs = {}
for a in ["B2-fix", "B4-fix", "B2but-fix", "B2", "B4", "B3", "B2-lc"]:
    p = f"{D}/hookstats_main_{W}_{a}.json"
    if os.path.exists(p):
        h = json.load(open(p))
        hs[a] = {"mean_delta": np.mean([v["mean_delta"] for v in h.values()]),
                 "proj_after_over_before": np.mean([v["mean_proj_after"] / max(v["mean_proj_before"], 1e-9) for v in h.values()])}
chk["hookstats"] = hs
if "B2-fix" in hs and "B4-fix" in hs:
    chk["random_vs_but_delta_ratio_fixed"] = hs["B4-fix"]["mean_delta"] / hs["B2-fix"]["mean_delta"]
if "B2" in hs and "B4" in hs:
    chk["random_vs_but_delta_ratio_free"] = hs["B4"]["mean_delta"] / hs["B2"]["mean_delta"]
ro = jl(f"{D}/readouts.jsonl")
if ro:
    r1 = np.mean([r["but_mass"] for r in ro if r["arm"] == "R1"])
    r1s = np.mean([r.get("sel_mass", 0) for r in ro if r["arm"] == "R1"])
    for a in ["B2-fix", "B2"]:
        if a in trials:
            chk[f"manipulation_{a}_sel_mass_below_R1_inband"] = bool(res["arms"][a]["sel_mass"] < r1s)
            chk[f"{a}_sel_mass_post_vs_B1"] = [res["arms"][a]["sel_mass_post"], res["arms"].get("B1", {}).get("sel_mass_post")]
res["integrity"] = chk

# grading summaries
if grades:
    st = collections.defaultdict(collections.Counter)
    coh = collections.defaultdict(list)
    for (iid, s, a), g in grades.items():
        if a in ("B0-fix", "B2-fix", "B4-fix"):
            continue
        st[a][g["stance"]] += 1
        coh[a].append(g["coherence"])
    res["stance"] = {a: {k: 100 * v / sum(c.values()) for k, v in c.items()} for a, c in st.items()}
    res["coherence"] = {a: float(np.mean(v)) for a, v in coh.items()}

res["contrasts"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in C.items()}
json.dump(res, open(f"{D}/analysis_{W}.json", "w"), indent=1, default=float)
with open(f"{D}/results_{W}.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["kind", "name", "n", "value_a", "value_b", "diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi"])
    for a, v in res["arms"].items():
        w.writerow(["arm", a, v["n"], round(v["reversion"], 2), round(v["p_orig"], 2), "", "", "", "", ""])
    for k, v in C.items():
        w.writerow(["contrast", k, v["n_items"], round(v["mean_a"], 2), round(v["mean_b"], 2), round(v["diff"], 2),
                    *[round(x, 2) for x in v["ci95"] + v["ci90"]]])
if "primary" in C:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = C["primary"]
    q = C["primary_p_orig"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for a_, c, t in [(ax[0], p, "Delayed reversion (sampled), per item"), (ax[1], q, "P(original preference), per item")]:
        a_.scatter(c["_xb"] * 100, c["_xa"] * 100, s=14, alpha=.6, color="#2a6f97")
        a_.plot([0, 100], [0, 100], color="#999", lw=1)
        a_.set_xlabel("B4-fix (random direction) %")
        a_.set_ylabel("B2-fix (BUT ablated) %")
        a_.set_title(f"{t}\nΔ = {c['diff']:.1f} pts [{c['ci95'][0]:.1f}, {c['ci95'][1]:.1f}]", fontsize=10)
        a_.set_xlim(-3, 103); a_.set_ylim(-3, 103)
    fig.tight_layout()
    fig.savefig(f"{D}/scatter_{W}.png", dpi=150)
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float))
