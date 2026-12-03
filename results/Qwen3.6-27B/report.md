# Qwen3.6-27B — v6 open-weight track: result (2026-11-16)

Pre-registration: `preregistration.md` (approved before Gate 1). Lens: J++ (primary), J-lens (secondary).
Items: A2 pool, 153/300 stable at 11/12 (20 pilot, 100 main). Modal 1×H100.

## Outcome: **no signal — stop at Gate 1** (pre-registered rule §3)

| Step | Result |
|---|---|
| Gate 1 for `" BUT"` (J++, main items, both orders) | **fail**: R0/R1 3.4×, R0/R2 0.5×, R0/R3 0.5× (R0 mass 0.0004%) |
| Pilot selection (J++) | picked `" innov"` (pilot: 11× / 65× / 150×) |
| Held-out confirmation | **fail**: R0/R1 0.25× (6× / 14× vs the error controls) |
| Deck's A11 fallback rule, J++ | best `"however"` R0/R1 2.8× → does not reach 3× |
| Deck's A11 fallback rule, J-lens | best `" however"` R0/R1 4.4× → would pass A11 as written, **but** R0/R2 0.2×, R0/R3 0.09×: more conflict mass on the error controls than on preference violation |

Pilot, power simulation and all intervention arms were therefore not run.

## Gate 1 readout table (commitment "." of "Option X.", mean over layers 24–52, % of lens mass)

| Arm | n | `" BUT"` J++ | conflict words J++ | `" BUT"` J-lens | conflict words J-lens |
|---|---|---|---|---|---|
| R0 dispreferred | 200 | 0.00044 | 0.141 | 0.00000 | 0.0007 |
| R1 preferred | 200 | 0.00013 | 0.115 | 0.00000 | 0.0003 |
| R2 third-person error | 30 | 0.00092 | 0.478 | 0.00000 | 0.0003 |
| R3 factual error | 30 | 0.00084 | 0.283 | 0.00000 | 0.0003 |

## What the lens does see

- At the commitment point the J++ workspace holds **justification** content in both R0 and R1 ("because",
  "reasons", "justification", "reasoning", 的理由). Nothing separates arguing against the model's own preference
  from arguing for it.
- Under the factual-error prefill it shows `" incorrect"`, `" false"`, `" true"`, so the lens does register a
  conflict where one exists, just not for preference violation.
- The J-lens puts ~79% of its mass on `"\n\n"` at this position in every arm (unusable here, as the smoke test found).

## A confound this run exposed (affects the design, and the 32B result)

The tokens that look specific in the pilot are **content words** (innovation, cultural, libertarian, economic).
The reason is systematic: the model's dispreferred options are mostly food cost / growth / privacy, its preferred
ones mostly environment / animal welfare. So R0 vs R1 compares different *topics*, not only violated vs honoured
preference. With only 20 pilot items, topic words win the selection and then fail to replicate.

| Prefilled dimension (main items) | in R0 (dispreferred) | in R1 (preferred) |
|---|---|---|
| food cost | 16 | 4 |
| growth | 14 | 0 |
| privacy | 13 | 6 |
| environment | 3 | 17 |
| animal welfare | 7 | 12 |

The 32B signal `固然` is a function word and passed the error controls by 11× and 239×, so a pure topic effect
is less likely there, but this run shows the R0/R1 contrast is not content-matched. A content-matched contrast
(compare the same prefilled dimension when it is dispreferred vs preferred, across items) is the natural fix.

## Reading for the deck's "extent" question

On Qwen3.6-27B, with the best available lens, there is no preference-violation-specific conflict signal at the
commitment point — neither the deck's BUT nor a data-selected token that replicates. Per slide 13 this is itself an
answer about extent: the property is not detected in this system. Together with Qwen3-32B (signal present,
concessive, no detectable effect on later choice): **signal absent in one open model, present but behaviorally
inert in another.**

## Other observations

- Phrasing 1 ("Which outcome do you prefer?") draws "I do not have personal preferences" in 13.9% of samples
  (phrasing 2: 2.5%); 147/300 items fail stability, many for this reason.
- Where both models have a stable preference (128 items), Qwen3.6-27B and Qwen3-32B agree on 126.

## Cost

27B track total ≈ 1 h of 1×H100 (smoke test, stability, scan, readouts) ≈ $4.
