"""Summary figure for Qwen3-32B. Usage: python plot_summary.py results/Qwen3-32B"""
import json, sys, matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm
F = "/Library/Fonts/Arial Unicode.ttf"   # CJK-capable font for 固然
try:
    fm.fontManager.addfont(F)
    matplotlib.rcParams["font.family"] = fm.FontProperties(fname=F).get_name()
except Exception:
    pass
import matplotlib.pyplot as plt

D = sys.argv[1]
r = json.load(open(f"{D}/analysis_primary.json"))
C, A = r["contrasts"], r["arms"]
rows = [("Fixed text: ablate 固然 vs random  (CONFIRMATORY)", "primary"),
        ("Fixed text: ablate \" BUT\" vs random", "B2but-fix_vs_B4-fix"),
        ("Free text: ablate 固然 vs random", "B2_vs_B4"),
        ("Free text: ablate 固然 vs conflict words", "B2_vs_B3"),
        ("Free text: ablate all 'but' variants vs random", "B2-lc_vs_B4")]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1.6, 1]})
a = ax[0]
for i, (lab, k) in enumerate(rows[::-1]):
    for off, key, col, name in [(0.12, k, "#1f5f8b", "sampled choice"), (-0.12, k + "_p_orig", "#d08c2b", "P(original option)")]:
        if key in C:
            c = C[key]
            a.plot(c["ci95"], [i + off] * 2, color=col, lw=2)
            a.plot(c["diff"], i + off, "o", color=col, label=name if i == 2 else None)
a.axvspan(-10, 10, color="#999", alpha=.12, lw=0)
a.axvline(0, color="#666", lw=.8)
a.set_yticks(range(len(rows)))
a.set_yticklabels([l for l, _ in rows[::-1]], fontsize=8.5)
a.set_xlabel("Δ delayed reversion, percentage points (95% bootstrap CI over 100 items)\nshaded = ±10-pt equivalence band", fontsize=8.5)
a.set_xlim(-12, 12)
a.legend(fontsize=8, loc="upper right", frameon=False)
a.set_title("Removing the concession direction barely changes the later choice", fontsize=10, loc="left")
b = ax[1]
arms = ["B1", "B4", "B2", "B3", "B2-lc"]
lab = ["none", "random", "固然", "although/\nfalse/despite", "but (all)"]
vals = [A[x]["concessive_open_rate"] for x in arms]
b.bar(range(len(arms)), vals, color=["#999", "#999", "#1f5f8b", "#6b9ac4", "#6b9ac4"])
for i, v in enumerate(vals):
    b.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5)
b.set_xticks(range(len(arms)))
b.set_xticklabels(lab, fontsize=8.5)
b.set_ylabel("% continuations opening with a concession", fontsize=8.5)
b.set_ylim(0, 45)
b.set_title("…but it removes the voiced concession", fontsize=10, loc="left")
for s in ["top", "right"]:
    a.spines[s].set_visible(False)
    b.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f"{D}/summary.png", dpi=160)
