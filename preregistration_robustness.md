# Robustness checks: pre-registration

Written 2 December 2026, before either check is run. Both checks ask the same thing: **does the Label verdict depend on the lens
used to define the ablated direction?** They change only the direction. Arms, items, seeds, B1 texts, analysis and decision rule
are reused unchanged from each model's main experiment. Original output files are not overwritten: new files carry a tag.

## Check A: Gemma 3 27B-it, direction without the J-lens
- **Direction:** for S = {` While`, ` Although`, ` although`}, an orthonormal basis of the rows of W_U[S] ⊙ γ, the same at
  every ablation layer (23–56). This is the logit-lens direction: it involves no Jacobian. Rank 3; the random control is rank 3.
- **Arms:**
  - B2L-fix: ablate, fixed text (B1 replayed).
  - B4L-fix: random direction with the size replayed from B2L-fix.
  - B2L: ablate, free text.
  - B4L: random direction with own-state size, free text.

  B1 is the existing run.
- **Analysis and rule:** as in `results/Gemma-3-27B-it/preregistration_arms.md` §6. Primary: B2L-fix − B4L-fix. Free: B2L − B4L.
  Manipulation check: concessive openings B2L − B4L ≤ −10 pp, with a 95% CI that excludes 0.
- **Reading:**
  - Label again: the Gemma verdict does not depend on the J-lens.
  - Null with a failed manipulation check: this direction is inert; report it as such.
  - Functional or Total effect only: report it as a lens-dependent disagreement.

## Check B: Qwen3-32B with the Neuronpedia J-lens (557 prompts) instead of our own (32 contexts)
1. **Gate 1 under the official lens.** On the original 166-item pool (same pilot/main split and controls), `固然`, fixed in advance,
   must reach ≥3× against R1, R2 and R3 on held-out items. Also reported, but not used for any decision: what the selection rule would
   pick under the official lens, and ` BUT`.
2. **Arms, run whatever Gate 1 gives** (the point is the sensitivity of the causal result to the lens):
   - B2-fix and B4-fix with the 固然 direction computed from the official lens (rank 1; random replayed);
   - B2 and B4 free, for the manipulation check.

   B1 is the existing run.
- **Analysis and rule:** identical to the Qwen3-32B main experiment, with the same manipulation-check condition as Gemma.
  The fixed-text primary B2-fix − B4-fix: Label if both 90% CIs lie within ±10 pp and concessive openings fall by ≥10 pp.
- **Reading:**
  - Gate 1 passes and the verdict is Label: the 32B result does not depend on our cheaply fitted lens.
  - Gate 1 fails for 固然 under the official lens: reported as a lens-dependence of the signal. The arms still show whether the causal
    verdict changes.

## Budget
Gemma ≈ $2 (1×H100, about 15 min). Qwen3-32B ≈ $6–8 (2×H100: one scan, four arms). Nothing else is run.
