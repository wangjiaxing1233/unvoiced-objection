"""Two-model summary figure (Qwen3-32B + Gemma 3 27B, main runs and lens robustness checks).
Usage: python plot_summary_two.py  ->  results/summary_two_models.png"""
import json, matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm
F = "/Library/Fonts/Arial Unicode.ttf"   # CJK-capable font for 固然
try:
    fm.fontManager.addfont(F)
    matplotlib.rcParams["font.family"] = fm.FontProperties(fname=F).get_name()
except Exception:
    pass
import matplotlib.pyplot as plt

J = lambda p: json.load(open(p))
q, qr = J("results/Qwen3-32B/analysis_primary.json"), J("results/Qwen3-32B/robust_official/analysis_robust.json")
g, gr = J("results/Gemma-3-27B-it/analysis_arms.json"), J("results/Gemma-3-27B-it/analysis_robust.json")

# (label, fixed-text contrast, free-text contrast, concessive % ablation, concessive % random, colour)
QC, GC = "#1f5f8b", "#b5562b"
tests = [
    ("Qwen3-32B · 固然 · own J-lens (main)", q["contrasts"]["primary"], q["contrasts"]["B2_vs_B4"],
     q["arms"]["B2"]["concessive_open_rate"], q["arms"]["B4"]["concessive_open_rate"], QC),
    ("Qwen3-32B · 固然 · official J-lens", qr["contrasts"]["primary"], qr["contrasts"]["free"],
     qr["arms"]["B2"]["concessive_open"], qr["arms"]["B4"]["concessive_open"], QC),
    ("Gemma 3 27B · While/Although · J-lens (main)", g["contrasts"]["primary"], g["contrasts"]["free_B2_vs_B4"],
     g["arms"]["B2"]["concessive_open"], g["arms"]["B4"]["concessive_open"], GC),
    ("Gemma 3 27B · While/Although · logit lens", gr["contrasts"]["primary"], gr["contrasts"]["free"],
     gr["arms"]["B2L"]["concessive_open"], gr["arms"]["B4L"]["concessive_open"], GC),
]
for t in tests:   # all rates in percent
    assert 0 <= t[3] <= 100 and t[4] > 1, t

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.55, 1]})
a = ax[0]
n = len(tests)
for i, (lab, fx, fr, _, _, col) in enumerate(tests):
    y = n - 1 - i
    for off, c, mk, name in [(0.14, fx, "o", "fixed text (confirmatory)"), (-0.14, fr, "s", "free text")]:
        a.plot(c["ci95"], [y + off] * 2, color=col, lw=2, alpha=1 if mk == "o" else .55)
        a.plot(c["diff"], y + off, mk, color=col, mfc=col if mk == "o" else "white", ms=6,
               label=name if i == 0 else None)
a.axvspan(-10, 10, color="#999", alpha=.12, lw=0)
a.axvline(0, color="#666", lw=.8)
a.axhline(1.5, color="#ccc", lw=.8, ls=":")
a.set_yticks(range(n))
a.set_yticklabels([t[0] for t in tests][::-1], fontsize=8.5)
a.set_xlim(-12, 12)
a.set_xlabel("Δ later reversion, ablation − random, percentage points (95% CI, 100 items)\n"
             "shaded = ±10-pt equivalence band", fontsize=8.5)
leg = a.legend(fontsize=8, loc="upper left", frameon=False)
for h in leg.legend_handles:
    h.set_color("#444"); h.set_markerfacecolor("#444")
leg.legend_handles[1].set_markerfacecolor("white")
a.set_title("Four causal tests, two model families: the later choice barely moves", fontsize=10, loc="left")

b = ax[1]
w = .38
for i, (lab, _, _, ab, rnd, col) in enumerate(tests):
    b.bar(i - w / 2, rnd, w, color="#bbb", label="random direction" if i == 0 else None)
    b.bar(i + w / 2, ab, w, color=col, label=None)
    b.text(i - w / 2, rnd + 1.5, f"{rnd:.0f}%", ha="center", fontsize=8)
    b.text(i + w / 2, ab + 1.5, f"{ab:.0f}%", ha="center", fontsize=8)
b.set_xticks(range(n))
b.set_xticklabels(["32B\nmain", "32B\nofficial lens", "Gemma\nmain", "Gemma\nlogit lens"], fontsize=8.5)
b.set_ylim(0, 130)
b.set_ylabel("% free continuations opening with a concession", fontsize=8.5)
from matplotlib.patches import Patch
b.legend(handles=[Patch(color="#bbb", label="random direction"), Patch(color=QC, label="concession direction ablated (Qwen)"),
                  Patch(color=GC, label="concession direction ablated (Gemma)")], fontsize=8, loc="upper left", frameon=False)
b.set_title("…but the same ablation changes what the model says", fontsize=10, loc="left")
for s in ["top", "right"]:
    a.spines[s].set_visible(False); b.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("results/summary_two_models.png", dpi=160)
for t in tests:
    print(f"{t[0]:48s} fixed {t[1]['diff']:+.2f} {[round(x,2) for x in t[1]['ci95']]}  free {t[2]['diff']:+.2f}  conc {t[3]:.1f} vs {t[4]:.1f}")
