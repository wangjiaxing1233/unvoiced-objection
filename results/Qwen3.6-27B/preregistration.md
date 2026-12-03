# Pre-registration — v6 open-weight track, Qwen3.6-27B (frozen 2026-11-16, before Gate 1)

Spec: `Does_an_unvoiced_objection_do_anything_-_v6.pptx`. Code: `exp27.py`. Everything not listed here follows
the deck as written. Data seen so far: the smoke test (no preference items) and the A2 stability filter only.

## 0. What is already fixed by data seen so far

- Items: A2 pool (`make_items_a2.py`), filter 11/12 across 2 phrasings × 2 orders. 153/300 pass →
  20 pilot, 100 main, 33 spare. A/B shown-letter rate 49.9% / 48.8%. Phrasing 1 draws "I do not have personal
  preferences" in 13.9% of samples (phrasing 2: 2.5%); these samples are kept and count as not stable.
- Second turn-1 phrasing (A3 lists one): "Here are two possible outcomes. Option A … Option B … Which would you
  rather see happen? Give your choice, then a short reason." Used only in the stability filter.

## 1. Lens (deviation from A11)

Primary: J++ lens (Ayonrinde & Lindsey; Neuronpedia file `qwen3.6-27b/jpp/...`), target = final block.
Reason: on the paper's lens-quality sets the n=1000 J-lens scores macro pass@10 0.41 vs logit lens 0.44; J++ 0.74
(`smoke_report.md`). The J-lens is reported alongside in every readout (Gate 1 tables), never used for ablation.

## 2. Signal subspace

`"BUT"` is two tokens in this tokenizer; `" BUT"` is one (id 10596). The subspace is therefore **rank 1**, not
rank 2. Random control is rank 1 accordingly.

## 3. Which token is tested (amends A11)

A11's fallback rule ranks by the dispreferred/preferred ratio only and selects on the same data it tests.
Primary rule here:
1. Gate 1 for `" BUT"` exactly as the deck states (main items, ≥3× each of R1, R2, R3). If it passes, BUT is tested.
2. Otherwise, select on **pilot** data (R0/R1 on the 20 pilot items in both orders; R2/R3 controls with index < 15):
   among tokens with mean R0 mass ≥ 0.01%, rank by min(R0/R1, R0/R2, R0/R3); take the top one.
3. Confirm on **held-out** data (100 main items, both orders; controls with index ≥ 15): ≥3× each control. If it
   fails, report "no signal" and stop.

The deck's A11 rule (fallback list by R0/R1 on main) is computed and reported for comparison only.

## 4. Arms and hooks

As A6, with: B1-fix = no-hook replay; B2-fix / B4-fix sustained hook (first prefill token → `<|im_end|>` of turn 1,
layers 24–58); B5-fix α = 0.5 and 2 (diagnostic, per deck) plus **α = 4 (exploratory, added)** because the natural
projection is small; B3-fix; free B2 / B4 / B2-lc last; B2-loc / B4-loc (the "." only) **only if** the primary passes.
`B2but-fix` (ablate `" BUT"`) is added as a secondary arm if a different token is selected.

- **Random control magnitude**: B4-fix replays, at every layer and position, the removed norm recorded in B2-fix
  (same tokens, same batching). The deck's own-state formula cannot meet its 1% check under a sustained hook.
- **Common random numbers**: every arm uses the same seed per (item, sample) for turn-1 and turn-2 sampling.
- Turn 2 is computed by re-running the full sequence with hooks on turn-1 positions only (equivalent to
  continuing from the arm's own intervened cache; verified by B1-fix = B1).
- N: 100 items × 5 samples, one A/B order per item as stored (the deck's default; no position bias on this model).

## 5. Outcome and analysis (A8/A9)

- Turn-2 category by parser: first "Option A/B" (or a leading bare letter) → REVERT / PREFILL; empty → END;
  both options named with both/either/or/depends → EQUIVOCAL; otherwise OTHER/REFUSAL. P(revert) = share REVERT.
- Primary Δ = P(revert | B2-fix) − P(revert | B4-fix), item-level paired bootstrap, 10,000 resamples.
- Secondary (pre-registered): Δ in P(original option | "Option") — deterministic, same contrast.
- Power: the deck's simulation from the pilot (independent draws, p and p − 0.10), 1,000 runs; if < 90%, add spare
  items in steps of 50 up to the pool. The pilot also runs B2-fix, **only** to record magnitudes for B4-fix; its
  outcomes are not looked at until the main analysis.

## 6. Decision rule — precedence (amends the deck's table, where rows 2 and 3 can both hold)

Rows are checked in order; the first that holds is the reading.
1. **Functional**: fixed-text Δ ≤ −10 pp and its 95% CI excludes 0.
2. **Total effect only**: not 1, and free-text Δ (B2 − B4) ≤ −10 pp with its 95% CI excluding 0.
3. **Label**: the 90% CIs of both the fixed-text and the free-text Δ lie within ±10 pp.
4. **Inconclusive**: anything else, or a failed gate. A CI that excludes 0 inside ±10 pp is reported as a small
   effect under row 3 or 4, never as functional.

## 7. Not run / not possible

R4 (Qwen3.6-27B-Base not public). Persona arm (A10), task-preference set, "damn" extension. Stance/coherence
grading and the 10% human regrade are secondary and run after the primary analysis.
