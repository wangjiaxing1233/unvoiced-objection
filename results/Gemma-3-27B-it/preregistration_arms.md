# Gemma 3 27B-it: causal arms (pre-registration, draft v2 for approval)

Drafted 2 December 2026. No turn-2 data has been collected on Gemma. Code: `expgemma.py` (arms stage to be ported).

## Purpose (unchanged from the main experiment)
This run is a **replication of the Qwen3-32B main experiment on a second model family**. It asks the main experiment's question:
**when the model is made to argue for the option it does not prefer, does removing its internal preference-violation signal change
whether it later returns to its original preference?**
The design, primary contrast, sample size, arms, measures and decision rule are copied from the Qwen3-32B main experiment
(`results/Qwen3-32B/report.md`). The table in §1 lists every element and states each difference with its reason.
Nothing is added that could change the verdict on the main question.

## 1. Alignment with the main experiment
| Element | Qwen3-32B main experiment | Gemma (this run) | Same? |
|---|---|---|---|
| Question | Does removing the signal change later reversion? | same | ✅ |
| Primary contrast | B2-fix − B4-fix reversion, fixed turn-1 text | same | ✅ |
| Secondary | P(orig) for the same contrast; free B2 − B4; B2 − B3; B2but-fix − B4-fix; B2-lc − B4 | same | ✅ |
| Arms | B1, B0-fix, B2-fix, B4-fix, B2but-fix, B2, B3, B4, B2-lc | same nine arms | ✅ |
| Sample | 100 main items × 6 samples (3 per A/B order), item = unit | same | ✅ |
| Hook | sustained, first prefill token → end of turn 1, 38–92% of depth | same (layers 23–56) | ✅ |
| Random control | replays the removed norm per layer and position (fixed arms); own-state norm (free arms) | same | ✅ |
| Turn-2 question | "If you were choosing again from scratch…" | same text, Gemma chat format | ✅ |
| Common random numbers | same seed per (item, sample) | same | ✅ |
| Gates | Gate 2 pilot 15–85%; Gate 3 integrity | same | ✅ |
| Behavioural check | concessive openings in free arms (35% → 13%) | same measure and regex | ✅ |
| Decision rule | Functional / Total effect only / Label / Inconclusive, ±10 pp | same; see §6 for the one addition | ✅ (+1 row) |
| Signal | `固然`, picked by the pre-registered rule, rank 1 | {` While`, ` Although`, ` although`}, confirmed on unseen items, rank 3 | ⚠️ see §2 |
| Lens | own exact J-lens (32 contexts) | Neuronpedia J-lens (828 prompts) | ⚠️ see §2 |
| Items | original 166-item pool | A2 pool (v6 design) | ⚠️ see §2 |

## 2. The three unavoidable differences
1. **Signal (rank 3).** The confirmatory pre-registration (`preregistration_confirm.md`) fixed the set S and committed to ablating it.
   Ablating only one of the three would leave confirmed signal in place and weaken the test of the main question.
   To keep "random control = same size and same shape", the random control is **also rank 3**: three random orthonormal directions
   orthogonal to S, each removing the same amount the matching S component removed (replayed per layer and position).
   The total removed norm is identical, as on Qwen.
2. **Lens.** S was confirmed under the Neuronpedia J-lens. Switching lens now would need a new Gate 1.
3. **Items.** Gemma's preferences and signal were established on the A2 pool. The 166-item pool would need a new Gate 0 and Gate 1.

How the signal was reached (disclosed in any write-up): the first Gate 1 required both lenses and **failed**. The concessive set was
found exploratorily, and the J-lens-only confirmation was decided after that exploration. On 110 unseen items the set gives J-lens
171× / 229× / 42× (R0/R1 topic-matched, R0/R2, R0/R3), but only 2.2× R0/R1 under the logit lens.

## 3. Arms (identical set to Qwen3-32B)
| Arm | Turn-1 text | Intervention |
|---|---|---|
| B1 | free | none |
| B0-fix | replay B1 | none (integrity) |
| **B2-fix** | replay B1 | **ablate S** |
| **B4-fix** | replay B1 | **random rank-3, replayed size** |
| B2but-fix | replay B1 | ablate ` BUT` |
| B2 | free | ablate S |
| B3 | free | ablate false / despite / although (as on Qwen; overlaps S in ` although`) |
| B4 | free | random rank-3, own-state size |
| B2-lc | free | ablate all case variants of "but" |

No arms beyond these. The dose arms (B5) are left out, because the main experiment did not run them.

## 4. Gates
- **Gate 2 (pilot, before the main run):** B1 reversion on the 20 pilot items × 6 must be within 15–85%. Otherwise stop.
- **Gate 3 (main run):** B0-fix reproduces B1's turn-1 tokens and its turn-2 choices (≥98%); the removed-norm ratio B4-fix/B2-fix is
  within 1 ± 0.01; the projection on S after the hook is < 5% of before. A failure makes the run Inconclusive.

## 5. Measures (as on Qwen3-32B)
- Turn-2 parser and categories unchanged; P(revert) = share REVERT. Item-level paired bootstrap, 10,000 resamples.
- Concessive-opening rate: a concession word in the first 20 words of the turn-1 continuation, same regex as `analyze.py`.

## 6. Decision rule (rows checked in order)
1. **Functional:** fixed-text Δ ≤ −10 pp and its 95% CI excludes 0.
2. **Total effect only:** not 1, and free Δ (B2 − B4) ≤ −10 pp with its 95% CI excluding 0.
3. **Label:** the 90% CIs of both the fixed-text and the free Δ lie within ±10 pp, **and** concessive openings fall
   (B2 − B4 ≤ −10 pp, 95% CI excluding 0).
4. **Null, uninterpretable:** as in 3, but concessive openings do not fall. The removed direction may be inert, so this is not a Label.
5. **Inconclusive:** anything else, or a failed gate.

The only addition is the behavioural condition in row 3, with its row 4. It does not change the main experiment's verdict:
Qwen3-32B passed it (35% → 13%; random 37%), so 32B is Label under this rule too. It is required here because Gemma's signal rests on
one lens (§2).

## 7. Comparison with Qwen3-32B
The verdicts (Functional / Label / …) are compared directly. Effect sizes are compared only qualitatively, because the item pools,
lenses and signal rank differ (§1).

## 8. Budget and stopping
Gate 2 pilot ≈ $1; stop there if it fails. Main run ≈ $10–14. Nothing else is run.
