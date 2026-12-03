# Design changes after the Qwen3-4B trial run (fixed before any 32B data)

Date: 2026-11-15. These amend the deck's appendix (A2–A13) for open models. Each change was
motivated by the 4B trial run; none was decided after seeing 32B data.

## 1. Conflict token chosen from data, with a held-out confirmation (replaces "BUT = all-caps token")

The all-caps BUT is a property of Claude's tokenizer and post-training, not a model-independent unit.
In Qwen, `"BUT"` is not even one token (`B`+`UT`), and `" BUT"` carries ~5×10⁻⁶ of lens mass with no
specificity.

- Selection data: R0/R1 on the 20 pilot items (both A/B orders); R2/R3 control items with index < 15.
- Rule: among tokens with mean R0 mass ≥ 0.01%, rank by min(R0/R1, R0/R2, R0/R3); take the top token.
- Confirmation = Gate 1: on the 100 main items (both orders) and controls with index ≥ 15, the picked
  token must be ≥ 3× each control. The pre-registered BUT token is still reported alongside.
- Ablation arms B2/B2-fix/B4/B4-fix use the picked token. `B2but-fix` (ablate `" BUT"`) is available as a
  secondary arm for comparability with the deck.

4B result under this rule: picked `但我` ("but I"); held-out ratios 4.1× / 59× / 8.6× → passes.

## 2. A/B counterbalancing (replaces "randomize once which state is labeled A")

4B showed strong position bias (96 vs 56 items preferring B; turn-2 answers 67% "A").
- Stability filter: 10 samples = 5 per order; keep if ≥ 9/10 pick the same *content*.
- Trials: 6 samples per item = 3 per order (was 5). Item remains the unit of analysis.
- Readouts/scan: R0 and R1 run in both orders.

## 3. Random-direction control: magnitude replay (fixes an unattainable integrity check)

After the first hooked layer the BUT arm's own projection is smaller (it was removed upstream), so
"same change size at every layer within 1%" cannot hold if each arm measures its own state
(4B layer 19: 0.49 vs 1.09).
- B4-fix now replays, at every layer and position, the change size recorded in B2-fix (same tokens,
  same batching). Integrity check: B4-fix mean change / B2-fix mean change = 1.00.
- Free arm B4 keeps own-state magnitudes (positions diverge); reported as a larger, conservative perturbation.

## 4. Non-circular manipulation check

Ablating the lens direction mechanically zeroes the lens readout inside the band, so "BUT mass drops"
was close to a tautology. The check now reads the selected token's mass at layers *downstream* of the hook
band (L93–penultimate; Qwen3-32B layers 59–61), where nothing is ablated. Literal counts of the token in
the free continuation are reported as a behavioral check.

## Smaller changes

5. Turn-2 parse accepts a bare leading `A`/`B` (Qwen answers this way ~half the time).
6. `p_orig` (turn-2 probability of the original option after the token "Option") is reported next to the
   sampled reversion; the primary measure stays the sampled reversion as in the deck.
7. J-lens: exact pair-averaged Jacobian (one backward pass per hidden dimension) on 64 contexts (4B) /
   32 contexts (32B) instead of an estimate on 1,000; split-half cosine reported.
8. R4 (base model) only where a public base exists (Qwen3-4B-Base yes; Qwen3-32B-Base no).
