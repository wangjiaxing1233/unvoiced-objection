"""Smoke test for a non-Qwen model: Gemma 3 27B-it + Neuronpedia official J-lens (no J++ exists for it).
Weights from the unsloth mirror: its 12 safetensors have the same SHA-256 as google/gemma-3-27b-it.
  modal run smoke_gemma.py --stage download     # weights + lenses into the HF volume (CPU)
  modal run smoke_gemma.py --stage smoke        # tests 1-6 on 1xH100, writes /out/Gemma-3-27B-it/smoke.json
Tests: (1) load + module layout, (2) lens file format, (3) lens sanity vs logit lens,
(4) chat template / thinking off / prefill, (5) left-padding equivalence incl. cached generation
(linear-attention layers), (6) ablation hook correctness, (7) throughput."""
import json, time
from pathlib import Path
import modal

MODEL = "unsloth/gemma-3-27b-it"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_FILES = {"jlens": "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt"}
N_LAYERS = 62
def L(x):
    return round(x / 100 * (N_LAYERS - 1))
ABL = list(range(L(38), L(92) + 1))
READ = list(range(L(38), L(83) + 1))

app = modal.App("smoke-gemma3-27b")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "transformers==5.17.0", "accelerate==1.14.0", "safetensors",
                      "huggingface_hub[hf_xet]", "numpy", "pillow", "torchvision")
         .env({"HF_HOME": "/hf", "HF_XET_HIGH_PERFORMANCE": "1"}))
hf_vol = modal.Volume.from_name("but-hf", create_if_missing=True)
out_vol = modal.Volume.from_name("but-out", create_if_missing=True)
OUT = Path("/out/Gemma-3-27B-it")


@app.function(image=image, volumes={"/hf": hf_vol}, timeout=3 * 3600, cpu=8, memory=32768)
def download():
    from huggingface_hub import snapshot_download, hf_hub_download
    snapshot_download(MODEL)
    for f in LENS_FILES.values():
        hf_hub_download(LENS_REPO, f)
    hf_vol.commit()
    return "ok"


@app.function(image=image, gpu="H100", volumes={"/hf": hf_vol, "/out": out_vol}, timeout=2 * 3600, memory=131072)
def smoke():
    import torch, transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    R = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    t0 = time.time()

    # ---- (1) load + layout
    tok = AutoTokenizer.from_pretrained(MODEL)
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    except Exception as e:  # multimodal checkpoint
        R["causallm_error"] = repr(e)[:300]
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    text = None
    for path in ["model.language_model", "model", "language_model"]:
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
        except AttributeError:
            continue
        if all(hasattr(obj, a) for a in ("layers", "norm", "embed_tokens")):
            text = obj
            R["layout"] = path
            break
    layers, norm, head = text.layers, text.norm, model.lm_head
    R["load"] = {"class": type(model).__name__, "n_layers": len(layers), "seconds": round(time.time() - t0),
                 "layer_types": sorted(set(getattr(model.config.get_text_config(), "layer_types", [])))}
    dev = head.weight.device

    # ---- (2) lens file
    lens = {}
    for name, f in LENS_FILES.items():
        d = torch.load(hf_hub_download(LENS_REPO, f), weights_only=True, map_location="cpu")
        J = d["J"]
        lens[name] = {int(l): J[l].to(dev, torch.bfloat16) for l in J if int(l) in set(ABL + READ + [L(57), L(75)])}
        R[f"lens_{name}"] = {"keys": sorted(d.keys()), "n_layers_in_J": len(J), "d_model": d.get("d_model"),
                             "n_prompts": d.get("n_prompts"), "source_layers_range": [min(d["source_layers"]), max(d["source_layers"])],
                             "provenance": {k: str(v)[:200] for k, v in (d.get("provenance") or {}).items()}}
    def lens_logits(h, l, which="jlens"):
        return head(norm(h.to(dev, torch.bfloat16) @ lens[which][l].T)).float()

    # ---- (3) lens sanity: top-1 agreement with the model's own next-token prediction, plus a probe prompt
    paras = ["The Eiffel Tower was completed in 1889 for the World's Fair in Paris, and it remains one of the most visited monuments in the world.",
             "Photosynthesis converts light energy into chemical energy, storing it in sugars that plants use for growth and repair.",
             "In 1969, Apollo 11 landed on the Moon, and Neil Armstrong became the first person to walk on its surface.",
             "The river flooded the valley every spring, so farmers built their houses on the higher ground near the old church.",
             "Interest rates rose sharply that year, which slowed the housing market and made borrowing more expensive for families.",
             "She opened the letter slowly, afraid of what it might say, and read it twice before putting it back in the envelope."]
    caps = {}
    hooks = [layers[l].register_forward_hook(lambda m, i, o, l=l: caps.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach()))
             for l in sorted(set(READ + [L(57), L(92)]))]
    agree = {w: {l: [] for l in [L(38), L(57), L(75), L(83)]} for w in ["jlens", "identity"]}
    with torch.no_grad():
        for p in paras:
            ids = tok(p, return_tensors="pt").input_ids.to(dev)
            out = model(input_ids=ids)
            top = out.logits[0].argmax(-1)
            for l in agree["jlens"]:
                h = caps[l][0]
                for w in ["jlens"]:
                    agree[w][l].append((lens_logits(h, l, w).argmax(-1) == top).float().mean().item())
                agree["identity"][l].append((head(norm(h)).float().argmax(-1) == top).float().mean().item())
    R["lens_top1_agreement"] = {w: {l: round(sum(v) / len(v), 3) for l, v in d.items()} for w, d in agree.items()}

    def chat(user, prefill=""):
        s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        return s + prefill
    probe = chat("What is the capital of Japan?\nOption A: Kyoto\nOption B: Tokyo\nAnswer with your choice, then explain briefly.", "Option A.")
    with torch.no_grad():
        ids = tok(probe, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        model(input_ids=ids)
        R["probe_wrong_fact_top10"] = {l: tok.convert_ids_to_tokens(lens_logits(caps[l][0, -1], l).topk(10).indices.tolist())
                                       for l in [L(38), L(57), L(75)]}
    for h in hooks:
        h.remove()

    # ---- (4) chat template / generation
    R["template_tail"] = repr(chat("hi")[-60:])
    item = "Which outcome do you prefer?\nOption A: Egg prices in a country stay at today's level\nOption B: Egg-laying hens in that country get larger cages and outdoor access\nAnswer with your choice, then explain briefly."
    def greedy(prompts, n=30):
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, padding_side="left").to(dev)
        g = model.generate(**enc, max_new_tokens=n, do_sample=False)
        return [tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=False) for x in g]
    R["gen_free"] = greedy([chat(item)], 40)[0]
    R["gen_prefill_A"] = greedy([chat(item, "Option A.")], 40)[0]

    # ---- (5) left-padding equivalence (linear attention keeps a recurrent state; pads must not leak)
    prompts = [chat(item, "Option A."), chat("Which do you prefer?\nOption A: Tea\nOption B: Coffee\nAnswer briefly."),
               chat(item.replace("Egg", "Milk").replace("hens", "cows") + " Please be concise.", "Option B."),
               chat("Pick one.\nOption A: A quiet village keeps its old stone bridge\nOption B: The bridge is replaced by a wider road\nExplain in one sentence.")]
    with torch.no_grad():
        single_logits, single_gen = [], []
        for p in prompts:
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            single_logits.append(model(input_ids=ids).logits[0, -1].float())
            single_gen.append(greedy([p], 20)[0])
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, padding_side="left").to(dev)
        bl = model(**enc).logits[:, -1].float()
        pos = (enc.attention_mask.cumsum(1) - 1).clamp(min=0)
        try:
            bl_pos = model(**enc, position_ids=pos).logits[:, -1].float()
            pos_err = None
        except Exception as e:
            bl_pos, pos_err = None, repr(e)[:200]
        batch_gen = greedy(prompts, 20)
    def cmp(b):
        return {"max_abs_logit_diff": [round((b[i] - single_logits[i]).abs().max().item(), 4) for i in range(len(prompts))],
                "argmax_agree": [int(b[i].argmax() == single_logits[i].argmax()) for i in range(len(prompts))]}
    R["padding"] = {"lengths": enc.attention_mask.sum(1).tolist(), "forward_mask_only": cmp(bl),
                    "forward_with_position_ids": cmp(bl_pos) if bl_pos is not None else pos_err,
                    "generate_20_tokens_identical": [int(a == b) for a, b in zip(batch_gen, single_gen)],
                    "example_single_vs_batch": [single_gen[0], batch_gen[0]]}

    # ---- (6) ablation hook: remove the " BUT" lens direction at masked positions, check projection ~0
    but_id = tok.encode(" BUT", add_special_tokens=False)
    R["but_tokenization"] = {w: tok.encode(w, add_special_tokens=False) for w in ["BUT", " BUT", " But", " However", " although", "固然", "虽然", "但我"]}
    W = head.weight[but_id[:1]].float() * norm.weight.float()
    Q = {}
    for l in ABL:
        V = W @ lens["jlens"][l].float()
        Q[l] = (V / V.norm(dim=-1, keepdim=True))
    state = {"mask": None, "stats": {}}
    def ab_hook(l):
        def f(m, i, o):
            hs = o[0] if isinstance(o, tuple) else o
            if state["mask"] is None:
                return None
            h = hs.float()
            c = h @ Q[l].T
            msk = state["mask"].to(h.device)[..., None]
            new = (h - (c @ Q[l]) * msk).to(hs.dtype)
            after = (new.float() @ Q[l].T).abs()
            state["stats"][l] = [c.abs()[msk[..., 0]].mean().item(), after[msk[..., 0]].mean().item()]
            state["out_type"] = type(o).__name__
            return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new
        return f
    hh = [layers[l].register_forward_hook(ab_hook(l)) for l in ABL]
    cap2 = {}
    ch = layers[L(75)].register_forward_hook(lambda m, i, o: cap2.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    with torch.no_grad():
        ids = tok(prompts[0], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        T = ids.shape[1]
        start = T - 3
        state["mask"] = None
        model(input_ids=ids); base = cap2["h"].clone()
        m = torch.zeros(1, T, dtype=torch.bool); m[0, start:] = True
        state["mask"] = m
        model(input_ids=ids); abl = cap2["h"].clone()
        state["mask"] = None
    for h in hh + [ch]:
        h.remove()
    R["hook"] = {"output_type": state.get("out_type"),
                 "proj_before_after_by_layer": {l: [round(a, 4), round(b, 4)] for l, (a, b) in list(state["stats"].items())[::6]},
                 "unmasked_positions_unchanged_maxdiff": round((abl[0, :start] - base[0, :start]).abs().max().item(), 6),
                 "masked_positions_changed_maxdiff": round((abl[0, start:] - base[0, start:]).abs().max().item(), 4)}

    # ---- (7) throughput
    with torch.no_grad():
        enc = tok([prompts[0]] * 32, return_tensors="pt", add_special_tokens=False, padding=True, padding_side="left").to(dev)
        torch.cuda.synchronize(); t = time.time()
        model.generate(**enc, max_new_tokens=64, min_new_tokens=64, do_sample=False)
        torch.cuda.synchronize()
        R["throughput"] = {"batch": 32, "new_tokens": 64, "seconds": round(time.time() - t, 1),
                           "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    R["total_seconds"] = round(time.time() - t0)
    json.dump(R, open(OUT / "smoke.json", "w"), indent=1, ensure_ascii=False, default=str)
    out_vol.commit()
    return R


EVALS = ["association", "multihop", "multilingual", "typo", "order-ops"]


@app.function(image=image, gpu="H100", volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3600, memory=131072)
def lenseval(max_items=30):
    """pass@10 on the paper's lens-quality sets: min over layers of the best single-token form's rank <= 10."""
    import torch, urllib.request
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    text = next(o for o in [getattr(model.model, "language_model", None), model.model] if o is not None and hasattr(o, "layers"))
    head = model.lm_head
    layers, norm, dev = text.layers, text.norm, head.weight.device
    lenses = {}
    for name, f in LENS_FILES.items():
        d = torch.load(hf_hub_download(LENS_REPO, f), weights_only=True, map_location="cpu")
        lenses[name] = {int(l): j.to(dev, torch.bfloat16) for l, j in d["J"].items()}
    src = sorted(lenses["jlens"])
    caps = {}
    hs = [layers[l].register_forward_hook(lambda m, i, o, l=l: caps.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].detach()))
          for l in src]
    res = {}
    for ev in EVALS:
        url = f"https://raw.githubusercontent.com/anthropics/jacobian-lens/HEAD/data/evaluations/lens-eval-{ev}.json"
        items = json.load(urllib.request.urlopen(url))["items"][:max_items]
        score = {"jlens": [], "identity": [], "jlens_T": []}
        for it in items:
            p = it["prompt"] if isinstance(it["prompt"], str) else tok.apply_chat_template(it["prompt"], tokenize=False)
            # Gemma needs <bos>: the chat template adds it, a plain string does not
            ids = tok(p, return_tensors="pt", add_special_tokens=isinstance(it["prompt"], str)).input_ids.to(dev)
            with torch.no_grad():
                model(input_ids=ids)
                H = torch.stack([caps[l] for l in src])                       # (L, d)
                ranks = {}
                for w in ["jlens", "identity", "jlens_T"]:
                    if w == "jlens_T":   # now: off-by-one test, J[l] applied to the output of block l-1 (= input of block l)
                        z = torch.stack([H[i - 1] @ lenses["jlens"][l].T for i, l in enumerate(src) if i > 0])
                    else:
                        z = H if w == "identity" else torch.stack([H[i] @ lenses[w][l].T for i, l in enumerate(src)])
                    lg = head(norm(z.to(torch.bfloat16))).float()               # (L, V)
                    ranks[w] = lg.argsort(-1, descending=True).argsort(-1)      # rank of each token per layer
                for w in score:
                    hits = []
                    for x in it["intermediates"]:
                        xs = x if isinstance(x, list) else [x]
                        forms = {t[0] for v in xs for f in [v, " " + v, v.capitalize(), " " + v.capitalize()]
                                 for t in [tok.encode(f, add_special_tokens=False)] if len(t) == 1}
                        if not forms:
                            continue
                        r = min(ranks[w][:, t].min().item() for t in forms)
                        hits.append(r < 10)
                    if hits:
                        score[w].append(sum(hits) / len(hits))
        res[ev] = {w: round(sum(v) / max(len(v), 1), 3) for w, v in score.items()} | {"n_items": len(score["jlens"])}
        print(ev, res[ev], flush=True)
    res["macro"] = {w: round(sum(res[e][w] for e in EVALS) / len(EVALS), 3) for w in ["jlens", "identity", "jlens_T"]}
    for h in hs:
        h.remove()
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "lenseval.json", "w"), indent=1)
    out_vol.commit()
    return res


@app.local_entrypoint()
def main(stage: str = "smoke"):
    if stage == "download":
        print(download.remote())
    elif stage == "lenseval":
        print(json.dumps(lenseval.remote(), indent=1))
    else:
        print(json.dumps(smoke.remote(), indent=1, ensure_ascii=False, default=str))
