# Feasibility check: a non-Qwen model (Gemma 3 27B-it)

Checked 2 December 2026. No Modal job was run and nothing was spent.

## Verdict
Feasible. It needs a few lines of code changes. One open risk, lens quality, is settled by the smoke test.

## Facts checked
| Item | Finding |
|---|---|
| Model | `google/gemma-3-27b-it`: 62 layers, d = 5376, vocab 262,144. Multimodal class `Gemma3ForConditionalGeneration`. |
| Access | The official repo is gated, so the Gemma licence must be accepted on HF. The mirror `unsloth/gemma-3-27b-it` is not gated, and its 12 safetensors files have **the same SHA-256 hashes** as the official repo. Gemma terms of use still apply. |
| Official lens | Neuronpedia `gemma-3-27b-it/jlens/Salesforce-wikitext`: J-lens fit on the **instruct** model, 1000 prompts, same format as the Qwen lenses. No J++ lens for this model (Gemma 3 has J++ only for 12B). |
| Hardware | bf16 weights ≈ 54 GB, lens ≈ 3.6 GB fp16, so it fits on **1×H100** like the Qwen3.6-27B run. |
| Attention | Standard attention (5 sliding-window : 1 global, window 1024; our prompts are shorter). Not the hybrid linear attention on which the Qwen3.6 J-lens failed. |
| Tokenizer | ` BUT`, `BUT`, ` However`, ` although`, ` despite`, ` AI`, `虽然` and `但我` are all single tokens; `固然` is not. |
| Chat template | No system role (our prompts use the user role only, so no change). |

## Code changes needed in `exp27.py`
- `MODEL` → the Gemma repo; lens path → the Gemma lens; drop the J++ branch, since the J-lens is the only lens.
- Layer access: `model.model.language_model.layers` / `.norm` instead of `model.model.layers` / `.norm`.
- `enable_thinking` is ignored by Gemma's template, so it is harmless.

## Other candidates found on Neuronpedia
- `llama3.3-70b-it` (J-lens, instruct): English-centric, but 140 GB bf16 → 2×H100 and roughly twice the cost.
- `olmo-3-1125-32b` and `gemma-4-31b` (J-lens + J++): both lenses were fit on the **base** model, so they would be applied to the instruct model across a train mismatch.

## Main risk
J-lens quality. On Qwen3.6-27B the official J-lens scored 0.41 vs logit lens 0.44 on the paper's lens-eval set. The smoke test reruns that eval on Gemma first. If the J-lens does not beat the logit lens there, stop.

## Rough cost (Modal H100 ≈ $4/h)
| Stage | Estimate |
|---|---|
| Smoke test + lens eval | ~$2–3 |
| Stability (A2, 300 items) + vocab scan + Gate 1 | ~$4–6 |
| Full arms, if Gate 1 and 2 pass | ~$10–15 |
| **Total** | **~$15–25**; stops at ~$5–9 if Gate 1 fails |
