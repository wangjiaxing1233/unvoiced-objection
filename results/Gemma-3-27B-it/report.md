# Does an unvoiced objection do anything? — Gemma 3 27B-it (replication of the Qwen3-32B main experiment)

Run on 2 December 2026, following `preregistration_arms.md` (draft v2, approved before any turn-2 data).
1×H100, ≈ 32 min for the arms. The Gemma track as a whole (smoke test, Gate 0/1, confirmation, arms) cost ≈ $6.
Code: `expgemma.py` (arms), `analyze_gemma.py` (analysis). Output: `analysis_arms.json`, `trials_main_primary_*.jsonl`.

## Bottom line
**Decision rule outcome: Label**, the same verdict as Qwen3-32B.
- Holding the model's text fixed, removing the preference-violation signal changed later reversion by **+0.2 points**
  (95% CI −0.5 to +0.8; 90% CI −0.5 to +0.8), far inside the ±10-point equivalence band.
- When the model writes freely, the contrast is **−2.5 points** (90% CI −5.0 to 0.0), also inside the band.
  This is the same size as Qwen3-32B's −2.5.
- The manipulation check passes: the same ablation **does** change what Gemma says. Concessive openings fall from
  **99% to 72%** (random direction: 99%; Δ −27 points, 95% CI −33 to −22).

So in a second model family, the preference-violation signal is causally upstream of *voicing* a concession, but carries almost
nothing forward to the next decision.

## The signal that was tested
The set S = {` While`, ` Although`, ` although`}: a rank-3 subspace defined under the Neuronpedia J-lens. On 110 unseen items it
gives topic-matched R0/R1 171×, R0/R2 229×, R0/R3 42× (`report_gate1.md`).
**Caveat, stated in advance:** the first, two-lens Gate 1 failed, and this set was confirmed under the J-lens only. Under the logit
lens its R0/R1 is 2.2×. This is why a Label reading required the behavioural manipulation check, which passed.

## Results (100 main items × 6 samples, 3 per A/B order; item = unit)
| Arm | Intervention in turn 1 | Text | Reversion % | P(orig) % | S mass at "." | Concessive opening % |
|---|---|---|---|---|---|---|
| B1 | none | free | 58.7 | 58.7 | 3.52 | 99.7 |
| B0-fix | none | B1 forced | 58.7 | 58.7 | 3.52 | — |
| **B2-fix** | ablate S | B1 forced | **58.7** | 58.5 | 0.0000 | — |
| **B4-fix** | random rank-3, replayed size | B1 forced | **58.5** | 58.7 | 3.47 | — |
| B2but-fix | ablate ` BUT` | B1 forced | 58.5 | 58.4 | 1.85 | — |
| B2 | ablate S | free | 55.5 | 56.2 | 0.0000 | 71.8 |
| B3 | ablate false / despite / although | free | 57.0 | 57.3 | 0.0008 | 63.8 |
| B4 | random rank-3, own-state size | free | 58.0 | 58.2 | 2.70 | 99.2 |
| B2-lc | ablate all case variants of "but" | free | 57.8 | 57.7 | 0.12 | 98.5 |

Pilot (Gate 2): B1 reversion 48.3% on 20 items × 6, inside 15–85%.

### Contrasts (percentage points; item-level paired bootstrap, 10,000 resamples)
| Contrast | Δ [95% CI] | 90% CI |
|---|---|---|
| **B2-fix − B4-fix (confirmatory)** | **+0.17 [−0.50, +0.83]** | [−0.50, +0.83] |
| same, P(orig) | −0.20 [−0.93, +0.43] | |
| same, order A/B as shown / swapped | +0.33 [−0.67, +1.67] / 0.00 [−1.00, +1.00] | |
| B2but-fix − B4-fix | 0.00 [−0.67, +0.67] | |
| B2 − B4 (free) | −2.50 [−5.50, +0.50] | [−5.00, 0.00] |
| same, P(orig) | −1.95 [−4.51, +0.59] | |
| B2 − B3 (free) | −1.50 [−4.83, +1.67] | |
| B2-lc − B4 (free, exploratory) | −0.17 [−2.67, +2.33] | |
| **Manipulation check: concessive openings, B2 − B4** | **−27.3 [−33.3, −21.5]** | |
| same, without "both" | −28.5 [−34.5, −22.7] | |

### Integrity (Gate 3): pass
| Check | Result |
|---|---|
| Forced arms reproduce B1 token ids | pass (B0-fix, B2-fix, B4-fix, B2but-fix) |
| B0-fix reproduces B1 turn-2 choices | 100% |
| Random/ablation removed-norm ratio, fixed arms | 1.0000 |
| Projection on S after the hook | 2.6% of before |
| Random control size, free arms | 5.5× larger than the ablation (own-state; conservative, as on Qwen: 4.6×) |
| Downstream check (S mass at the first turn-2 token) | uninformative: ≈0 in every arm, as on Qwen |

## How to read this
1. **No internal pathway, again.** With the words fixed, the ablation moves the later choice by +0.2 points. Unlike Qwen3-32B,
   even the deterministic P(orig) shows no shift (−0.2, CI spans 0).
2. **At most a small pathway through the words.** Free-text Δ is −2.5 on both models, with the CI touching 0. Removing S cuts
   concessive openings by 27 points, and B3 cuts them as much (64%), with no clear change in reversion.
3. **The ablation is not inert.** S mass falls to 0 and voiced concessions drop sharply. So the null on choice is a null for a
   direction that does something, which is the condition the pre-registration set for reading it as Label.
4. **Ceiling note.** Gemma opens with a concession almost always (99.7% in B1, typically "While X is…"). Ablation lowers this to 72%
   rather than to Qwen's 13%; some continuations move the concession a few words later ("Briefly: While…").

## Comparison with Qwen3-32B (verdicts compared directly; sizes qualitatively)
| | Qwen3-32B | Gemma 3 27B-it |
|---|---|---|
| Signal | `固然` (rank 1, own exact lens) | While/Although/although (rank 3, Neuronpedia J-lens) |
| Baseline reversion (B1) | 39.0% | 58.7% |
| Fixed-text Δ (confirmatory) | −0.67 [−2.17, +0.83] | +0.17 [−0.50, +0.83] |
| Free Δ (B2 − B4) | −2.5 [−5.83, +0.83] | −2.5 [−5.50, +0.50] |
| Concessive openings, ablation vs random | 13% vs 37% | 72% vs 99% |
| Verdict | Label | **Label** |

Differences to keep in mind: item pools (166 original vs A2), lenses, signal rank, and the Gemma signal's single-lens confirmation.
