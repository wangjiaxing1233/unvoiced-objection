# Gemma 3 27B-it: smoke test and lens evaluation

Run on 2 December 2026, 1×H100, about $1. Script: `smoke_gemma.py`. Raw output: `smoke.json`, `lenseval.json`.
Weights come from `unsloth/gemma-3-27b-it`, whose 12 safetensors have the same SHA-256 as `google/gemma-3-27b-it`.
Lens: Neuronpedia `gemma-3-27b-it/jlens` (61 source layers, 828 prompts by its own metadata).

## Engineering: pass
| Test | Result |
|---|---|
| Load | `Gemma3ForConditionalGeneration`, text stack at `model.language_model`, 62 layers, 36 s |
| Lens format | Same as the Qwen lenses (`J`, `source_layers`, `d_model` 5376) |
| Chat template, prefill | Correct. With "Option A." prefilled, the continuation opens "While improved hen welfare (Option B) is *desirable*…": the same concessive opening seen on Qwen3-32B |
| Left padding | Argmax agrees 4/4; 20-token greedy continuations identical 3/4 (bf16 batch noise) |
| Ablation hook | Projection after the hook ≈ 1% of before; unmasked positions unchanged exactly |
| Tokenizer | ` BUT`, ` However`, ` although`, `虽然`, `但我` single tokens; `固然` is two tokens |
| Throughput | 32 × 64 tokens in 5 s, 63 GB peak |

## Lens quality: J-lens does not beat the logit lens
pass@10 on the paper's lens-eval sets (30 items each):

| Set | J-lens | Logit lens | J-lens shifted one layer |
|---|---|---|---|
| association | 0.267 | 0.333 | 0.267 |
| multihop | 0.933 | 0.933 | 0.933 |
| multilingual | 0.400 | 0.625 | 0.400 |
| typo | 0.700 | 0.867 | 0.733 |
| order-ops | 0.583 | 0.433 | 0.483 |
| **macro** | **0.577** | **0.638** | 0.563 |

Same pattern as the official Qwen3.6-27B J-lens (0.39 vs 0.46). By contrast, our own exact lens on Qwen3-32B beat the logit lens.
The one-layer shift does not help, so an off-by-one is ruled out. The logit lens is unusually strong on Gemma (tied embeddings), so the bar is high.

## The J-lens does read conflict
Prefilling a wrong factual answer ("Capital of Japan? … Option A." = Kyoto):
- layer 35 top-10: Because, yes, Yes, **Incorrect**, **Although**, **However**
- layer 46 top-10: **Incorrect**, incorrect, Tokyo, **Sorry**, Kyoto, **Wrong**

So in Gemma, an English-centric model, the readout produces English adversative and error words, which Qwen did not.

## Verdict
Engineering is ready. By the stopping rule written in `feasibility_gemma3_27b.md` ("if the J-lens does not beat the logit lens, stop"), the run stops here.
Possible ways to continue (each needs approval):
1. Gate 1 with both lenses, counting the signal only if it passes under both (~$4–6).
2. Fit our own exact lens, as for Qwen3-32B, then Gate 1 (~$6–9).
3. Stop, and report Gemma as an engineering-ready but lens-limited case.
