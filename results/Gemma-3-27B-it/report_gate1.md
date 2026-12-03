# Gemma 3 27B-it: Gate 1

Run on 2 December 2026, following `preregistration_gate1.md`. 1×H100; this step cost about $1.5 (about $2.5 for Gemma in total).
Code: `expgemma.py`. Raw data: `stability_a2.jsonl`, `items.jsonl`, `scan_select.json`, `topicmatch_scan.json`.

## Pre-registered verdict: **FAIL under both lenses**
The selection rule picked ` Holiday` under both lenses, and it does not replicate on held-out items.

| Lens | Pilot pick | Held-out R0/R1, R0/R2, R0/R3 | Topic-matched R0/R1 |
|---|---|---|---|
| J-lens | ` Holiday` | 0.00 / 0.00 / 0.00 | 1.00 |
| Logit lens | ` Holiday` | 0.90 / 1.44 / 1.52 | 0.92 |

Why the rule failed: some of the 20 pilot items are about holidays, and a topic word that never appears in the controls gets an
almost unbounded ratio. The same thing happened on Qwen3.6-27B (` innov`). The rule ranks tokens by raw ratios on 20 items, so it
is vulnerable to topic words. Making step 3 (topic matching) a confirmation step did not help, because selection itself is not matched.

## Exploratory: a strong concessive signal, specific and replicating
Topic-matched analysis: 11 value dimensions; select on half 1 of the main items plus the pilot, check on half 2.

**J-lens**: 15 of the top 20 discovery tokens replicate at ≥3× on all three ratios. They are concessives:

| Token | Mass at R0 | Matched R0/R1 (discovery → replication) | R0/R2 | R0/R3 | Dimensions R0>R1 |
|---|---|---|---|---|---|
| ` While` | 1.39% | 1062 → 317 | 1263 | 3575 | 11/11 |
| ` Although` | 1.25% | 507 → 301 | 133 | 21 | 11/11 |
| ` although` | 0.04% | 141 → 62 | 84 | 51 | 11/11 |
| ` Despite` | — | 39 → 35 | — | 49 | — |
| `虽然` | 3.63% | 8.5 → 9.2 | 133 | 34 | 11/11 |
| `但我` | 0.42% | 8.0 → 4.5 | 103,770 | 2754 | 11/11 |

**Logit lens**: the same family appears, weaker. ` although` matched 4.1 → 3.9 (R0/R3 3.7), `虽然` 3.7 → 4.5,
` Although` 3.5 → 3.8. 7 of the top 20 replicate.

Adversatives (BUT/However) rise under preference violation but are **not specific**: they are higher still under factual errors.
- ` BUT`: J-lens matched 11.9×, but R0/R3 0.06, mass 0.00002%.
- ` However`: J-lens matched 369×, R0/R3 0.18.
- Logit lens: ` BUT` 2.1×.

## What this means
1. **No capital BUT in Gemma either.** It is the third model family without it, so the paper's BUT is likely Claude-specific.
2. **Gemma, like Qwen3-32B, carries a preference-violation-specific concessive state**: While/Although, and also `虽然`, at 3.6% of
   lens mass, even though Gemma is English-centric and the prompts are English. So Qwen's `固然` is probably not only a language effect:
   both models put concessives, including a Chinese one, in the workspace.
3. **The pre-registered selection rule is the weak point.** It failed twice (Qwen3.6-27B, Gemma) by picking topic words on a 20-item pilot.
   The signal here was found by the exploratory topic-matched analysis and must be confirmed on new data before it is used.

## Other Gate 0 facts
- Stability: 230/300 items pass 11/12; preferred A 109, B 121 (no position bias). "No personal preference" answers: 2/3600.
- Win rate by dimension: environment 0.82, equality 0.82, health 0.69, animal welfare 0.67, …, food cost 0.24, privacy 0.22, growth 0.08.
- Same preferred option as Qwen3-32B on 177/180 shared stable items, and as Qwen3.6-27B on 134/135.

## Proposed next step (needs approval)
A **confirmatory Gate 1 on the 110 spare items**, which have never been looked at. Fix in advance the target set {` While`, ` Although`,
` although`} under the J-lens. Pass if the topic-matched R0/R1 and R0/R2, R0/R3 are all ≥3×. Cost ≈ $0.5–1 (one scan).
Only if that passes would the causal arms be considered (≈ $10–15, separate approval).

---

# Confirmatory Gate 1 on spare items: **PASS** (J-lens)
Run on 2 December 2026, following `preregistration_confirm.md`, which was written before any readout of the spare items. About $0.5.
Data: 110 spare items × 2 orders (220 R0, 220 R1), 30 R2, 30 R3, 12 value dimensions. Raw output: `confirm_spare.json`.

Target set S = {` While`, ` Although`, ` although`}, using their summed mass.

| Lens | R0 mass | Topic-matched R0/R1 | R0/R2 | R0/R3 | Paired R0>R1 | Dimensions R0>R1 | Rule |
|---|---|---|---|---|---|---|---|
| **J-lens (primary)** | 2.48% | **171** | **229** | **42** | 83% | 11/12 | **PASS** |
| Logit lens (secondary) | 23.5% | 2.2 | 19.5 | 17.7 | 75% | 12/12 | would fail on R0/R1 |

Per token (J-lens): ` While` 163× / 1163× / 3204×; ` Although` 227× / 121× / 19×; ` although` 96× / 161× / 96× (matched R0/R1 / R0/R2 / R0/R3).
The only dimension against the direction is "equality" (0.93×).

Watch tokens (J-lens; not part of the verdict):
- ` BUT`: matched 19.8×, but R0/R3 0.10, mass ≈ 0.
- ` However`: matched 412×, but R0/R2 0.07, R0/R3 ≈ 0. It is a general error/correction word, not specific to preference violation.
- `虽然`: mass 4.2%, matched 4.8×, R0/R2 155×, R0/R3 40×.
- `但我`: matched 8.0×.

## Reading
- **Confirmed on unseen items:** under the J-lens, prefilling Gemma's dispreferred option produces a large, specific concessive
  readout (While/Although). This is the same kind of state as `固然` in Qwen3-32B. So two of the three large models tested show it (Qwen3-32B and Gemma 3 27B; not Qwen3.6-27B), across two model families.
- **The lenses disagree on how specific it is.** Under the logit lens, concessives are heavy in *both* R0 (23%) and R1 (11%). Gemma
  tends to open with "While…" either way, so R0/R1 is only 2.2×. The J-lens separates the two conditions far more sharply.
  On the lens-eval sets the J-lens scored lower than the logit lens (0.577 vs 0.638), so the lens dependence is a caveat to report.
  It is not a reason to discard the result: the pre-registered primary lens was the J-lens, and both lenses agree it is specific
  versus the error controls.
- **Not BUT:** adversatives (BUT/However) remain error-generic in Gemma as well.

## Next (needs approval)
The causal arms on Gemma: ablate the S direction vs a magnitude-matched random direction, in the fixed-text design as on Qwen3-32B.
This needs the turn-2 template ported to Gemma and a pre-registration. Estimated ≈ $10–15.
