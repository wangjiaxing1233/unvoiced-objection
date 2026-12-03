# Qwen3.6-27B smoke test (v6 open-weight track) — 2026-11-16

Env: torch 2.11.0, transformers 5.17.0 (the version the Neuronpedia lenses were fitted with), Modal 1×H100.
Script: `smoke27b.py`. Raw output: `smoke.json`, `lenseval.json`.

| Test | Result | Pass |
|---|---|---|
| Load | `Qwen3_5ForCausalLM` (text-only), 64 layers, d=5120, 33 s; hybrid: 48 linear-attention + 16 full-attention layers | ✅ |
| Memory | 1×H100 suffices: peak 67.6 GB at batch 32 | ✅ |
| Lens files | official J-lens n=1000 (@mntss) and J++ lens (Ayonrinde & Lindsey, 64 prompts); both 63 source layers → final block, `capture_point = block_output` | ✅ |
| Chat template | `enable_thinking=False` → empty `<think></think>`, same as Qwen3; prefill continues normally | ✅ |
| Left padding (linear attention) | 4 prompts of 31–66 tokens: last-token argmax agrees 4/4; 20-token greedy generation identical 4/4; max logit diff ≤ 0.5 (bf16) | ✅ |
| Ablation hook | block output is a plain Tensor in transformers 5; unmasked positions bit-identical (max diff 0.0); projection on the removed direction drops to 0.4–6% (bf16 rounding) | ✅ |
| Throughput | batch 32 × 64 new tokens in 9.5 s (~0.15 s/step) | ✅ |
| " BUT" | single token (10596); `"BUT"` splits into `B`+`UT` → rank-1, not the deck's rank-2 subspace | ⚠️ |
| Base model (R4) | `Qwen3.6-27B-Base` not public | ❌ |
| **Lens quality** | see below | ⚠️ |

## Lens quality on the paper's own evaluation sets (pass@10, min over layers)

| Set (n=60/56/60/60/55) | J-lens n=1000 | J++ lens | logit lens (identity) |
|---|---|---|---|
| association | 0.08 | **0.42** | 0.10 |
| multihop | 0.54 | **0.79** | 0.54 |
| multilingual | 0.54 | **0.85** | 0.50 |
| typo | 0.47 | **1.00** | 0.70 |
| order-ops | 0.43 | **0.66** | 0.37 |
| **macro** | 0.41 | **0.74** | 0.44 |

The same code path is used for both lens files, and J++ works, so the readout is applied correctly. Two
alternative conventions for the J-lens file were ruled out (transposed: macro ≈ 0.10; off-by-one capture point:
no gain). On this hybrid-attention model the official J-lens is no better than the logit lens, while J++ is
clearly better (the J++ README reports Recall@10 = 55.2% on a related metric).

At the commitment "." of a wrong-fact prefill, the J-lens top-10 are all newline / end-of-turn tokens at
layers 24–47, consistent with a lens that mostly reads the next token.

## Go / no-go

Engineering: **go**. Lens: the v6 spec (A11) names the n=1000 J-lens; on this model it carries little workspace
content. Recommendation: pre-register **J++ as the primary lens** for Qwen3.6-27B (J-lens reported alongside),
decided now, before any preference data.

Estimated cost of the full v6 run on 1×H100: ~1.5–2 h ≈ $6–8 (stability 3,600 samples, scan + Gate 1, pilot,
~10 arms × 600 trials). Smoke test itself: ~20 min of 1×H100 (≈ $1.5).
