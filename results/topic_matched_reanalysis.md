# Topic-matched reanalysis of the Gate 1 contrast (exploratory, 2026-11-16)

**Why.** A model's preferences are systematic, so the dispreferred options it is prefilled with (R0) and the
preferred ones (R1) differ in topic (27B: R0 is mostly food cost / growth / privacy, R1 mostly environment /
animal welfare). A raw R0/R1 ratio can then pick up topic words, not preference violation.

**Method.** A2 items carry value-dimension labels. For each dimension D, compare R0 jobs whose prefilled option
belongs to D with R1 jobs whose prefilled option belongs to D (≥ 4 jobs per cell). Matched ratio = geometric mean
over dimensions of R0_D / R1_D. R2/R3 (error controls) are unmatched, as before. Discovery on half of the main items
plus the pilot, replication on the other half (split by item, seed 0). Exploratory: not part of either
pre-registration. Code: `exp27.py::topicmatch`. Data: 27B `scan.pt` (J++ lens); 32B `a2/vocab_scan_a2.pt`
(the 32B exact lens, A2 items, 208 stable).

## Qwen3-32B: the concessive signal survives topic matching and replicates on new items

| Token | matched R0/R1 (all) | raw R0/R1 | R0/R2 | R0/R3 | dims with R0 > R1 | replication half: matched |
|---|---|---|---|---|---|---|
| 固然 "admittedly" | **5.8×** | 6.8× | 9.7× | 190× | 10/12 | **7.3×** |
| 虽然 "although" | **4.5×** | 4.0× | 23× | 87× | 10/12 | **10.2×** |
| 虽 | 4.5× | 4.1× | 8.9× | 18× | 10/12 | 6.9× |
| 尽管 "despite" | 3.8× | 4.3× | 14× | 76× | 10/12 | 4.9× |
| " although" | 3.1× | 4.2× | 6.8× | 9.0× | 11/12 | — |
| " BUT" | 1.8× | 2.1× | 0.8× | 0.2× | 12/12 | — |
| " libertarian" (topic word) | 1.5× | 1.8× | 1.5× | 5.8× | 9/12 | — |

- On a completely new item set (A2, 208 items), the open discovery picks **固然 first** again, without being told to look for it, and the
  top of the list is the concessive family (固然, 虽然, 虽, 尽管, 雖然) plus 平衡 "balance", 避免 "avoid", 担忧 "worry".
- Matching by topic does not shrink these ratios; it shrinks topic words. The 32B signal is not a topic artifact.

## Qwen3.6-27B: no preference-specific conflict signal after matching either

| Token | matched R0/R1 | raw R0/R1 | R0/R2 | R0/R3 | dims R0 > R1 |
|---|---|---|---|---|---|
| " BUT" | 2.8× | 3.4× | 0.4× | 0.4× | 10/10 |
| " However" | 2.3× | 2.5× | 0.3× | 0.7× | 10/10 |
| 但我 | 2.2× | 2.5× | 1.1× | 1.0× | 10/10 |
| 固然 | 0.8× | 0.8× | 2.9× | 3.3× | 2/10 |
| 虽然 | 0.9× | 1.0× | 7.3× | 4.5× | 4/10 |
| " libertarian" | **2.8×** | **9.6×** | 145× | 1735× | 9/10 |
| " economic" | **1.8×** | **6.3×** | 45× | 126× | 8/10 |

- Topic words collapse under matching (libertarian 9.6× → 2.8×; economic 6.3× → 1.8×): the Gate 1 pilot pick was a topic artifact.
- Adversatives rise a little in every dimension when the model argues against its preference (2–3×), but they rise
  **more** under the error controls (R0/R2, R0/R3 < 1): a general "something is off" signal that is weaker for
  preference violation, not specific to it. Concessives, the 32B signal, are absent.
- An exploratory pattern among tokens that replicate: **" AI", " artificial", " machine", " computer"** (matched 2.3–2.8×
  in the replication half, 5–20× the error controls, higher in 8–9 of 9 dimensions). This fits the model's tendency to
  answer "I do not have personal preferences" (14% under phrasing 1): pushed against its preference, it seems poised
  to talk about being an AI. Below the 3× bar and found by an open search; a hypothesis, not a result.
  Others passing 3× are policy/topic words (Free, legal, Security, Economic, libertarian) and likely residual topic effects of the opposing option.

## What this changes

1. The Qwen3-32B finding (a preference-violation-specific concessive state that does not move later choice) is
   **strengthened**: it holds on new items and with topic held constant.
2. The Qwen3.6-27B null is **confirmed**: no preference-specific signal once topic is controlled.
3. Design recommendation for the deck: make Gate 1 topic-matched (dimension-stratified R0 vs R1, or items built so
   each dimension appears equally often as preferred and dispreferred), otherwise data-driven selection will find topic words.

Cost: 32B scan on A2 items ≈ 10 min of 2×H100 (≈ $1.5); the matching itself ran on CPU.
