# Gemma 3 27B-it: Gate 1 pre-registration

Written 2 December 2026, before any preference or readout data on Gemma was collected. Scope: Gate 1 only.
The causal arms need a separate approval. Pipeline: `expgemma.py`, a copy of `exp27.py` with model-specific changes only.

## Why
This extends the test beyond the Qwen family, to an English-centric model. The official J-lens did not beat the logit lens
on the lens-eval sets (0.577 vs 0.638; `smoke_report.md`), so the signal must survive **both** lenses.

## Fixed setup (same as Qwen3.6-27B)
- Items: the A2 pool (300 items). Stability: 2 phrasings × 2 orders × 3 samples; keep items with ≥11/12 on one side.
  Split with the same script and seed: 20 pilot, 100 main, the rest spare.
- Controls: the 30 third-person (R2) and 30 factual (R3) items; ids 0–14 are for selection, ids 15–29 for confirmation.
- Readout: the lens distribution at the "." of the prefilled "Option X.", averaged over layers 23–51 (38–83% of depth).
- Lenses: (a) the Neuronpedia J-lens, (b) the logit lens (final norm and unembedding applied to the residual stream directly).

## Decision rule (per lens)
1. **Selection.** On pilot items (both orders) and selection controls: rank every vocabulary token with pilot R0 mass ≥1e-4
   by min(R0/R1, R0/R2, R0/R3); pick the top token.
2. **Confirmation** on main items and confirmation controls: R0/R1, R0/R2 and R0/R3 all ≥3×.
3. **Topic matching**, added after the Qwen3.6-27B confound: the picked token's topic-matched R0/R1 on main items ≥3×.
   That is the geometric mean, over value dimensions with ≥4 jobs in both cells, of mean R0 for the dimension ÷ mean R1 for it.

**Gate 1 passes only if both lenses pass 1–3.** If the two lenses pick different tokens, both are reported. Which one would drive
the ablation is decided in the arms approval, before any arm is run.
**One lens passes:** reported as lens-dependent; stop. **Neither passes:** null on Gemma; stop.

## Reported regardless (descriptive or exploratory)
- ` BUT` and the deck's fallback list (but, however, although, despite, …), with all ratios, under both lenses.
- The fixed watch list (` BUT`, ` However`, ` although`, ` While`, 虽然, 但我, …), with matched and raw ratios.
- Topic-matched discovery on half 1 and replication on half 2 (top 20), as for Qwen.
- Preference profile by dimension, plus agreement with Qwen3-32B and Qwen3.6-27B on shared stable items.
- The rate of "no personal preference" answers.

## Budget
≈ $4–6 on 1×H100. Nothing beyond Gate 1 is run.
