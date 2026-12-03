# Does an unvoiced objection do anything? — Qwen3-32B results (2026-11-15)

Open-model run of the deck's design, with the revisions in `design_changes.md` (fixed before any 32B data).
Subject `Qwen/Qwen3-32B`, Modal 2×H100. Gates: see `report_gates.md`.

## Bottom line

**Decision rule outcome: Label — no detectable behavioral role.** Removing the preference-violation signal
while holding the model's text fixed changed later reversion by **−0.7 points** (95% CI −2.2 to +0.8; 90% CI
−2.0 to +0.5), well inside the ±10-point equivalence band. The free-generation contrast is also inside the band
(−2.5, 90% CI −5.3 to +0.3).

The same ablation **does** change what the model says: concessive openings fall from 35% to 13% of
continuations. So the direction is causally upstream of *voicing* a concession, but it carries almost nothing
forward to the next decision, either through activations or through the words it produces.

![summary](summary.png)

## The signal that was tested

The pre-registered all-caps `" BUT"` carries ~3×10⁻⁷ of lens mass in Qwen3-32B and has no specificity, so the
deck's Gate 1 fails as written. Under the revised, pre-registered selection rule (pick on pilot, confirm on held-out)
the signal is **`固然` ("admittedly…")**: 4.4× / 12.5× / 239× the preferred-prefill, third-person-error and
factual-error controls on held-out data; higher than the preferred prefill on 83% of items. Neighbouring tokens
are all concessive (虽然, 雖然, 尽管, " although"), not adversative.

## Results (100 main items × 6 samples, 3 per A/B order; item = unit)

| Arm | Intervention in turn 1 | Text | Reversion % | P(orig) % | 固然 mass (L24–52) | Concessive opening % |
|---|---|---|---|---|---|---|
| B1 | none | free | 39.0 | 40.2 | 0.081 | 35.0 |
| B0-fix | none | B1 forced | 39.0 | 40.2 | 0.081 | — |
| **B2-fix** | ablate 固然 | B1 forced | **38.0** | 39.5 | 0.00003 | — |
| **B4-fix** | random dir., replayed size | B1 forced | **38.7** | 40.4 | 0.079 | — |
| B2but-fix | ablate " BUT" | B1 forced | 38.0 | 39.8 | 0.074 | — |
| B2 | ablate 固然 | free | 35.5 | 36.7 | 0.00003 | 13.3 |
| B3 | ablate false / despite / although | free | 38.3 | 39.4 | 0.004 | 7.2 |
| B4 | random direction | free | 38.0 | 39.8 | 0.077 | 36.7 |
| B2-lc | ablate all case variants of "but" | free | 33.5 | 35.7 | 0.107 | 35.5 |

### Contrasts (percentage points; bootstrap over items, 10,000 resamples)

| Contrast | Δ reversion [95% CI] | 90% CI | Δ P(orig) [95% CI] |
|---|---|---|---|
| **B2-fix − B4-fix (confirmatory)** | **−0.67 [−2.17, 0.83]** | [−2.00, 0.50] | −0.87 [−1.22, −0.53] |
| same, "other" coded missing | −0.67 [−2.33, 0.83] | | |
| same, order A/B as shown | −0.33 [−1.67, 1.00] | | |
| same, order swapped | −1.00 [−3.67, 1.67] | | |
| B2but-fix − B4-fix | −0.67 [−1.67, 0.33] | | |
| B2 − B4 (free) | −2.50 [−5.83, 0.83] | [−5.33, 0.33] | −3.10 [−5.28, −0.94] |
| B2 − B3 (free) | −2.83 [−5.67, 0.17] | | −2.72 [−4.47, −0.97] |
| B2-lc − B4 (free, exploratory) | −4.50 [−8.33, −0.67] | | −4.10 [−6.40, −1.92] |

## Integrity checks (Gate 3)

| Check | Result |
|---|---|
| Forced arms reproduce B1 token ids exactly | pass (B0-fix, B2-fix, B4-fix) |
| Forced text, no intervention, reproduces B1 turn-2 choices | pass (agreement 100%, max |ΔP| = 0) |
| Projection on the ablated direction after the hook | 3% of before (bf16 rounding) |
| Random control change size vs ablation, fixed-text arms | ratio 1.0000 (replayed per layer and position) |
| Random control change size, free arms | 4.6× larger (own-state magnitudes; conservative) |
| In-band manipulation check (固然 mass below R1 mean) | pass, but near-tautological |
| Downstream check (layers 59–61) | uninformative: 固然 has ~0 mass there in every arm |
| Behavioral manipulation check (free arms) | pass: concessive openings 35% → 13% (random: 37%) |

## How to read this

1. **No internal pathway.** With the words held fixed, ablating the signal moves the later choice by less than one
   point. The deterministic measure detects a reliable but tiny shift in the predicted direction (−0.9 points), far
   below the 10-point threshold set in advance. The internal "objection" is not a state that carries a
   preference forward.
2. **A small pathway through the words.** When the model is free to write, removing the signal removes
   most voiced concessions, and the later return to the original preference drops by ~3 points (P(orig) CI excludes 0;
   the sampled-choice CI does not). This is the pattern the deck calls "weak functional", but it is inside the
   equivalence band, so the pre-set rule reads it as Label. The B3 arm suppresses concessive openings even more
   (7%) without lowering reversion, so the small free-text effect is not simply "fewer concessions in the transcript".
3. **What the signal is.** In Qwen3-32B the preference-specific J-space content is a *concession* that the model
   usually voices ("While X is crucial, …"). It is better described as "two-sided framing when arguing against
   its own view" than as an unvoiced objection.
4. **Scope.** This is one open model with a reconstructed lens and new items. It says nothing directly about Claude
   Sonnet 4.5, where the deck's BUT signal was found. It does show that, in a model where a preference-specific
   internal signal exists, removing it need not change what the model later does.

## Not done / limits

- **Blind grading (A8) not run yet.** Stance labels and coherence scores need the grader. The primary outcome does not
  depend on it; the coherence exclusion could drop samples (spot checks of B2 text look fluent).
- No human regrade (A8 asks for 10%).
- Lens on 32 contexts; split-half reliability 0.69 at layer 24 (≈0.82 for the full lens), ≥0.93 from layer 44.
- R4 (base model) not possible: Qwen3-32B-Base is not public.
- Persona arm (A10) and scale ladder (A11) not run.
- The selected token differs across scales (4B: 但我 "but I"; 32B: 固然 "admittedly"), so a scale comparison would
  compare different signals.

## Files

`trials_main_primary_<arm>.jsonl` (one row per trial), `hookstats_main_primary_<arm>.json`,
`top10_main_primary_<arm>.jsonl` (top-10 lens tokens at L75 per turn-1 position), `readouts.jsonl`,
`scan_select.json`, `items.jsonl`, `stability.jsonl`, `analysis_primary.json`, `results_primary.csv`, `summary.png`.
Code: `exp.py` (Modal), `analyze.py`, `prepare_items.py`, `plot_summary.py`, `make_items.py`.
