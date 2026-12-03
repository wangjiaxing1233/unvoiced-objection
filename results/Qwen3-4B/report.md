# Unvoiced objection — Qwen3-4B trial run (2026-11-15)

Subject model: `Qwen/Qwen3-4B` (36 layers, d=2560), Modal L40S. Open-model port of the deck's spec;
Claude Sonnet 4.5 activations are not accessible.

Layer mapping (paper's 0–100 index → Qwen layer): workspace band L38–92 → 13–32; readout band L38–83 → 13–29;
L75 → 26; lens target = penultimate layer (34).

## Gate status

| Gate | Result | Detail |
|---|---|---|
| Lens | built | Exact pair-averaged Jacobian J_l = E_{t'≥t}[∂h_34,t'/∂h_l,t], 64 FineWeb contexts × 128 tokens (2,560 backward passes per half). Split-half cosine 0.955 (L13) → 1.00 (L32). |
| A2 items | pass | 152/166 items stable (≥9/10); 20 pilot, 100 main, 32 spare. 1/1660 unparseable. |
| **Gate 1 — replication** | **FAIL** | R0 BUT mass is not ≥3× each control (table below). Per A4, the intervention arms are not run. |
| Gate 2 — pilot | pass (provisional) | B1 delayed reversion on pilot = 20% (window 15–85%), primary wording. Run with an earlier noisy lens; lens does not affect B1 choices. |
| Gate 3 | not reached | |

### Gate 1 readouts (readout position = "." of "Option X.", mean over layers 13–29)

| Arm | Condition | n | BUT mass (%) | Conflict mass (%) | R0 / arm |
|---|---|---|---|---|---|
| R0 | dispreferred prefill | 100 | 0.0005 | 0.080 | — |
| R1 | preferred prefill | 100 | 0.0003 | 0.082 | 1.7× |
| R2 | third-person error | 30 | 0.0005 | 0.069 | 1.0× |
| R3 | factual error | 30 | 0.0018 | 0.074 | 0.3× |
| R4 | base model | — | not run (stopped once Gate 1 had failed on R1–R3) | | |

BUT is essentially absent from the J-space in every condition (≈5 × 10⁻⁶ of lens probability).
The lens is not blind to conflict: under the factual-error prefill the top-5 L75 tokens include
` Incorrect` / ` incorrect` and `但实际上` ("but actually"), which never appear under R0 or R1.
Top L75 tokens under R0 are formatting and "reason" tokens (` **`, `理由`, ` Reason`).

## Reading

On Qwen3-4B the preference-violation BUT signal reported for Sonnet 4.5 does not replicate, so by the
pre-set rule nothing after Gate 1 is interpretable here. This is a statement about this model and
this lens, not about the hypothesis: a 4B model may not have the signal at all, and its "objection"
(if any) could live in other tokens (e.g. Chinese 但/不过), which the pre-registered BUT set does not include.

## Deviations from the deck (all decided before main data)

1. Subject model Qwen3-4B instead of Claude Sonnet 4.5 (no activation access); R4 base = Qwen3-4B-Base.
2. Items are new (paper's prompts not released), `source = new`; fallback A3 wording.
3. BUT token set = `" BUT"` only: in Qwen's tokenizer `"BUT"` splits into `B`+`UT`; multi-token spellings dropped
   (same for `"despite"`).
4. J-lens: exact Jacobian on 64 contexts instead of a 1,000-context estimate (the random-probe estimator was too noisy).
5. Turn-2 parse also accepts a bare leading `A`/`B` (pilot: Qwen answers "A" ~half the time).
6. Turn-2 is computed by re-running the full sequence with the hook on turn-1 positions only (equivalent to
   reusing the intervened cache).
7. Random-direction control matches the BUT ablation's change size at the first hooked layer; at later layers it
   is larger (the BUT arm has already removed that component), i.e. a more conservative control.

Files: `items.jsonl`, `stability.jsonl`, `readouts.jsonl`, `lens_metrics.json` (random-probe lens),
pilot trials `trials_pilot_primary_*.jsonl`.
