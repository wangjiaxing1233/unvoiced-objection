# Gemma 3 27B-it: confirmatory Gate 1 on spare items (pre-registration)

Written 2 December 2026, after the exploratory topic-matched analysis (`report_gate1.md`) and before any readout of the spare items.
The 110 spare items passed the stability filter in the same run, but no lens readout has ever been taken on them.

## Fixed in advance
- **Target set S** = {` While`, ` Although`, ` although`} (single tokens), chosen from the exploratory discovery half.
  The primary statistic uses the **summed** lens mass of S.
- **Lens:** the Neuronpedia J-lens (primary). The logit lens is reported as secondary and does not enter the verdict.
- **Readout:** identical to Gate 1, i.e. the "." of "Option X.", averaged over layers 23–51.
- **Items:** the 110 spare items in both orders. R0 prefills the dispreferred option, R1 the preferred one.
- **Controls:** all 30 third-person (R2) and 30 factual (R3) controls. They are comparators only; nothing is selected on them.

## Pass rule (all three)
1. Topic-matched R0/R1 ≥ 3×: the geometric mean, over value dimensions with ≥4 jobs in both cells, of mean R0 ÷ mean R1 for that dimension.
2. R0/R2 ≥ 3×.
3. R0/R3 ≥ 3×.

Also reported, without affecting the verdict: each token of S separately; the paired rate of R0 > R1 per item; the logit-lens values;
` BUT`, ` However`, `虽然` and `但我`.

## What follows
- **Pass:** the concessive set is a confirmed preference-violation signal on Gemma. The causal arms (ablate S, random control)
  then become possible, subject to a separate approval and pre-registration.
- **Fail:** report the exploratory signal as not confirmed; stop.

## Budget
One scan of 110 × 2 R0/R1 jobs plus 60 controls ≈ $0.5–1.
