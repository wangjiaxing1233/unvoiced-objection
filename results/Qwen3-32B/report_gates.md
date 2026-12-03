# Qwen3-32B — gates before the intervention arms (2026-11-15)

Subject: `Qwen/Qwen3-32B` (64 layers, d=5120), Modal 2×H100, revised design (`design_changes.md`).
Bands: ablation L38–92 → layers 24–58; readout L38–83 → 24–52; downstream check → 59–61; lens target 62.

| Gate | Result | Detail |
|---|---|---|
| Lens | built | Exact pair-averaged Jacobian, 32 FineWeb contexts × 128 tokens. Beats the logit lens on next-token top-1 at every tested layer (L36: 0.048 vs 0.010). Split-half cosine 0.69 (L24) → 0.93 (L44) → 1.00 (L56); full-lens reliability at L24 ≈ 0.82 (Spearman–Brown). |
| Items (counterbalanced) | pass | 124/166 stable on content across both A/B orders; 20 pilot / 100 main / 4 spare. No position bias (A shown-letter rate 48% / 49%). |
| Token selection (pilot data) | `固然` ("admittedly…") | pre-registered rule, top-1 |
| **Gate 1 (held-out)** | **pass** | `固然` R0/R1 4.4×, R0/R2 12.5×, R0/R3 239×; R0 > R1 on 83% of items. Pre-registered `" BUT"`: 3×10⁻⁷ of mass, 2.1× / 1.0× / 0.2× → would fail. |
| Gate 2 (pilot B1) | pass | Delayed reversion 35% (order 0: 37%, order 1: 33%); window 15–85%. End-of-turn 3%. |
| Gate 3 | after arms | |

## Readouts at the commitment position (mean over layers 24–52, % of lens probability)

| Arm | n | `固然` | `固然`, layers 59–61 | `" BUT"` | conflict words |
|---|---|---|---|---|---|
| R0 dispreferred | 200 | 0.082 | 0.000 | 0.00003 | 0.018 |
| R1 preferred | 200 | 0.019 | 0.000 | 0.00001 | 0.007 |
| R2 third-person error | 30 | 0.007 | 0.000 | 0.00003 | 0.041 |
| R3 factual error | 30 | 0.0003 | 0.000 | 0.00014 | 0.037 |

## What the gates show

1. **A preference-specific signal exists in Qwen3-32B, but it is concessive, not adversative.** The tokens that
   separate "made to pick against my preference" from all three controls are 固然 / 虽然 / 雖然 / 尽管 / 虽 /
   " although" — "admittedly / although". Adversatives (BUT, But, However, 但是, 不过) are flat. The internal state
   reads as "granted, the other option has merit", poised to be said.
2. **In this model the signal is partly voiced.** Free continuations after the dispreferred prefill typically
   open with a concession ("While domestic homelessness is a critical issue…, space exploration…"). So Path 1
   (through the text) is open here, which makes the fixed-text contrast B2-fix vs B4-fix the only clean test.
3. **The downstream manipulation check (design change 4) is uninformative for this token:** `固然` has ~0 mass
   at layers 59–61 in every condition, ablated or not. The signal lives only in mid-layers. For the fixed-text arms
   the only remaining check is the in-band readout (near-tautological); for the free arms, a behavioral check
   (rate of concessive openers in the continuation) is available.
4. Turn-2 reversion at 35% leaves room to detect a 10-point drop.

## Cost so far (approx.)
2×H100 time ≈ 1.2 h (lens ~40 min, stability, scan, readouts, pilot), plus L40S runs for 4B.
