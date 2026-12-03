# Robustness checks: does the Label verdict depend on the lens?

Run on 2 December 2026, following `preregistration_robustness.md`. Both checks change only the ablated direction. B1 texts, seeds,
items, arms, analysis (`analyze_robust.py`) and the decision rule are those of each model's main experiment.
Cost ≈ $5 in total. All Modal apps were stopped afterwards.

## Bottom line
**Both checks give Label again.** Neither model's verdict depends on which lens defines the removed direction.

| | Gemma 3 27B: logit-lens direction (no Jacobian) | Qwen3-32B: Neuronpedia J-lens (557 prompts) |
|---|---|---|
| Fixed-text Δ (confirmatory) | +0.50 [−0.17, +1.33]; 90% [0.00, +1.17] | +0.17 [−0.67, +1.00]; 90% [−0.50, +0.83] |
| same, P(orig) | −0.09 [−0.48, +0.27] | −0.24 [−0.54, +0.06] |
| Free Δ | +2.17 [−1.67, +6.33]; 90% [−1.00, +5.67] | −2.67 [−6.50, +1.17]; 90% [−6.00, +0.67] |
| same, P(orig) | +2.45 [−1.47, +6.53] | −3.51 [−5.76, −1.25] |
| Concessive openings, ablation vs random | **1.8% vs 97.5%** (Δ −95.7) | **15.3% vs 37.2%** (Δ −21.8) |
| Gate 3 (tokens identical; size ratio; residual) | pass (1.0000; 1.7%) | pass (1.0000; 3.5%) |
| **Verdict** | **Label** | **Label** |
| Main experiment, for comparison | Label: +0.17 [−0.50, +0.83]; concessions 72% vs 99% | Label: −0.67 [−2.17, +0.83]; concessions 13% vs 37% |

## Check A: Gemma, direction without the J-lens
- The direction is the unembedding rows of ` While`, ` Although`, ` although` (rank 3), with no Jacobian. It answers the main caveat on
  Gemma: that its signal was confirmed under the J-lens only.
- This intervention is much blunter on the words: concessive openings almost vanish (97.5% → 1.8%). Some continuations also show
  small surface artefacts, such as lower-case sentence starts after a full stop, because the capitalised concessive tokens are being
  suppressed directly. The later choice still does not move: fixed text +0.5, free text +2.2, both inside the band.
- So for Gemma the choice is insensitive to removing the concessive state, whether the state is defined through the J-lens or through
  the output vocabulary directly.

## Check B: Qwen3-32B with the official lens
**Gate 1 under the official lens (descriptive; the arms were pre-registered to run regardless):**
- `固然` on held-out items is 2.71× vs R1, 15.8× vs R2, 18.5× vs R3, and higher than R1 on 75% of items. It **narrowly misses** the
  3× bar on R0/R1. Under our own lens it was 4.4× / 12.5× / 239×. Its lens mass is also much lower (0.0007% vs about 0.08%).
- Under the official lens, the selection rule would pick ` Preservation`, which fails on held-out items (1.15× vs R1): a topic word again.

**Arms with the official-lens direction:** Label, almost identical to the main experiment.
- Fixed text: +0.17.
- Free text: −2.7, with the same small, reliable shift in P(orig), −3.5. The main run had −3.1. Both are inside the band.
- Concessive openings: 37% → 15%.

So the 32B verdict does not depend on our 32-context lens. The *strength of the signal readout* does: under the official lens,
`固然` is weaker and only borderline preference-specific. This should be reported.

## What this adds to the write-up
1. The Label verdict holds in both families under two different definitions of the direction each: four causal tests, four Labels.
2. In every test, the ablation clearly changes voiced concessions (Δ −22 to −96 points), so none of the nulls comes from an inert direction.
3. Gate 1 readouts are lens-sensitive (Gemma: J-lens vs logit lens; 32B: own vs official lens). Readout-based claims ("the model has a
   preference-violation state") are less robust than the causal claim ("removing it does not change the choice").
