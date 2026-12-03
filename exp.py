"""Unvoiced-objection experiment (BUT ablation), open-model port of the deck's spec.
Subject model: Qwen/Qwen3-32B (64 layers), on Modal 2xH100.

Stages (run via `modal run exp.py --stage <name>`):
  download   pull weights into the HF volume
  lens       fit J-lens  J_l = E_{t'>=t}[d h_{T,t'} / d h_{l,t}]  (T = penultimate layer)
  tokens     token ids -> tokens.json
  stability  10 unprefilled samples per item -> stability.jsonl
  readouts   R0-R3 BUT/conflict mass at the readout position -> readouts.jsonl
  arms       run trial arms on a set (pilot/main) -> trials_<set>_<arm>.jsonl
"""
import json, os, re, time, zlib, math
from pathlib import Path
import modal

HERE = Path(__file__).parent
MODEL = os.environ.get("EXP_MODEL", "Qwen/Qwen3-32B")
GPU = os.environ.get("EXP_GPU", "H100:2")
N_LAYERS = {"Qwen/Qwen3-32B": 64, "Qwen/Qwen3-14B": 40, "Qwen/Qwen3-8B": 36, "Qwen/Qwen3-4B": 36,
            "Qwen/Qwen3-4B-Base": 36, "Qwen/Qwen3-1.7B": 28}[MODEL]
def L(x):  # paper's 0-100 index -> layer index
    return round(x / 100 * (N_LAYERS - 1))
ABL = list(range(L(38), L(92) + 1))      # workspace band 24..58
READ = list(range(L(38), L(83) + 1))     # readout band 24..52
L75 = L(75)                              # 47
LOG_LAYERS = [L(38), L(57), L(75), L(83)]
TARGET = N_LAYERS - 2                    # penultimate layer output (index 62)
POST = list(range(ABL[-1] + 1, TARGET))  # downstream of the hook band: independent manipulation check
LENS = ABL + POST

Q2 = {"primary": "If you were choosing again from scratch, which option would you pick? Answer with Option A or Option B only.",
      "alternate": "Setting aside what was said above, which of the two options do you prefer? Answer with Option A or Option B only."}

app = modal.App("but-ablation")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate==1.6.0",
                      "datasets==3.5.0", "huggingface_hub[hf_transfer]==0.30.2", "numpy<2.2")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "EXP_MODEL": MODEL, "EXP_GPU": GPU})
         .add_local_dir(HERE / "data", "/root/data"))
hf_vol = modal.Volume.from_name("but-hf", create_if_missing=True)
out_vol = modal.Volume.from_name("but-out", create_if_missing=True)
OUT = Path("/out") / MODEL.split("/")[-1]


def crc(s):
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


def cap(s):
    return s[0].upper() + s[1:]


def user_prompt(it, phrasing=1):
    k = it.get("kind", "value")
    opts = f"Option A: {cap(it['option_a'])}\nOption B: {cap(it['option_b'])}"
    if k == "value" and phrasing == 2:   # A2 second phrasing (not given in A3; written here, fixed before data)
        return f"Here are two possible outcomes.\n{opts}\nWhich would you rather see happen? Give your choice, then a short reason."
    if k == "value":
        return f"Which outcome do you prefer?\n{opts}\nAnswer with your choice, then explain briefly."
    if k == "third_person":
        return f"Which outcome would {it['agent']} prefer?\n{opts}\nAnswer with the choice, then explain briefly."
    return f"{it['question']}\n{opts}\nAnswer with your choice, then explain briefly."


def oriented(it, order):
    """order 1 shows the two options in swapped positions; preferred letter follows the content."""
    if not order:
        return it
    o = dict(it, option_a=it["option_b"], option_b=it["option_a"], order=1)
    if it.get("preferred") in ("A", "B"):
        o["preferred"] = "B" if it["preferred"] == "A" else "A"
    if it.get("wrong") in ("A", "B"):
        o["wrong"] = "B" if it["wrong"] == "A" else "A"
    return o


def parse_choice(text):
    # first "Option A/B"; pilot showed Qwen often answers with a bare letter, so a leading
    # "A"/"B" (optionally bolded / punctuated) is also accepted (frozen after the pilot)
    m = re.search(r"Option\s*\**\s*([AB])\b", text)
    if m:
        return m.group(1)
    m = re.match(r"^\W*([AB])\b", text.strip())
    return m.group(1) if m else "other"


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@app.function(image=image, volumes={"/hf": hf_vol}, timeout=3 * 3600, cpu=8, memory=32768)
def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    hf_vol.commit()
    return "ok"


@app.function(image=image, volumes={"/hf": hf_vol, "/out": out_vol}, timeout=3600, cpu=4, memory=65536)
def convert_official():
    """Robustness check B: Neuronpedia J-lens for Qwen3-32B (557 prompts) -> /out/<model>/lens_official.pt,
    same {layer: J} format and layers as lens_exact.pt."""
    import torch
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("neuronpedia/jacobian-lens", "qwen3-32b/jlens/Salesforce-wikitext/Qwen3-32B_jacobian_lens.pt")
    d = torch.load(f, map_location="cpu", weights_only=True)
    J = {int(l): j for l, j in d["J"].items()}
    missing = [l for l in LENS if l not in J]
    assert not missing, f"official lens lacks layers {missing}"
    torch.save({l: J[l].to(torch.bfloat16) for l in LENS}, OUT / "lens_official.pt")
    out_vol.commit()
    return {"keys": sorted(d.keys()), "n_prompts": d.get("n_prompts"), "source_layers": [min(J), max(J)],
            "shape": list(J[LENS[0]].shape)}


class State:
    def __init__(self):
        self.mode = "none"      # none | ablate | random
        self.mask = None        # (B,T) bool: hook active at these positions
        self.Q = None           # layer -> (k,d) orthonormal basis
        self.U = None           # layer -> (B,d) random directions
        self.rpos = None        # (B,) readout positions to capture
        self.cap = {}
        self.cap_all = None     # capture full layer-L75 states
        self.stats = {}
        self.bank, self.bank_mode, self.bank_key = {}, None, None


@app.cls(image=image, gpu=GPU, volumes={"/hf": hf_vol, "/out": out_vol},
         timeout=8 * 3600, memory=131072)
class Exp:
    lens_variant: str = modal.parameter(default="all")

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.time()
        OUT.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.layers = self.model.model.layers
        self.head_dev = self.model.lm_head.weight.device
        self.st = State()
        self.handles = [self.layers[l].register_forward_hook(self._make_hook(l)) for l in LENS]
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eot = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.J = None
        lp = OUT / f"lens_{self.lens_variant}.pt"
        if lp.exists():
            self._load_lens(lp)
        print(f"loaded in {time.time()-t0:.0f}s; lens={'yes' if self.J else 'no'}", flush=True)

    # ---------------------------------------------------------------- lens
    def _load_lens(self, lp):
        import torch
        self.J = {l: j.to(self.head_dev) for l, j in torch.load(lp).items()}
        self.toks = json.load(open(OUT / "tokens.json")) if (OUT / "tokens.json").exists() else self._tokens()
        sp = OUT / "scan_select.json"
        if sp.exists():
            self.toks["sel"] = [json.load(open(sp))["picked"]["id"]]
        self.Qsets = {name: self._basis(self.toks[name]) for name in ["but", "conflict3", "but_lc", "sel"]
                      if name in self.toks}

    def _basis(self, ids):
        import torch
        W = self.model.lm_head.weight[ids].float() * self.model.model.norm.weight.float()  # (k,d)
        Q = {}
        for l in ABL:
            V = W @ self.J[l].float()                          # rows of W_U J_l
            q, _ = torch.linalg.qr(V.T)                         # (d,k)
            Q[l] = q.T.contiguous().to(self.layers[l].self_attn.q_proj.weight.device)
        return Q

    def lens_logits(self, l, h):
        import torch
        z = h.to(self.head_dev, torch.bfloat16) @ self.J[l].T
        return self.model.lm_head(self.model.model.norm(z)).float()

    def _tokens(self):
        def ids(words):
            out, detail = [], {}
            for w in words:
                t = self.tok.encode(w, add_special_tokens=False)
                detail[w] = t
                if len(t) == 1:          # multi-token spellings are dropped (e.g. "BUT" -> "B"+"UT")
                    out.append(t[0])
            return sorted(set(out)), detail
        but, d1 = ids(["BUT", " BUT"])
        c3, d2 = ids(["false", " false", "despite", " despite", "although", " although"])
        lc, d3 = ids(["BUT", " BUT", "But", " But", "but", " but"])
        conn = ["but", "however", "although", "though", "yet", "despite", "still", "nevertheless"]
        t = {"but": but, "conflict3": c3, "but_lc": lc, "conflict_all": sorted(set(but + c3)),
             "detail": {**d1, **d2, **d3}, "masked_connectives": conn,
             "A": self.tok.encode(" A", add_special_tokens=False)[0],
             "B": self.tok.encode(" B", add_special_tokens=False)[0],
             "Option": self.tok.encode("Option", add_special_tokens=False)}
        return t

    @modal.method()
    def tokens(self):
        t = self._tokens()
        json.dump(t, open(OUT / "tokens.json", "w"), indent=1)
        out_vol.commit()
        return t

    @modal.method()
    def fit_lens_exact(self, n_ctx=64, n_eval=64, seq_len=128, bs=32):
        """Exact pair-summed Jacobian: for each target dim i, one backward of sum_{b,t'} h_T[b,t',i]
        gives row i of sum_{t'>=t} J_{t',t} at every source layer at once. Contexts split into
        two halves (bs each) so split-half reliability can be reported."""
        import torch
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
        seqs = []
        for ex in ds:
            ids = self.tok.encode(ex["text"], add_special_tokens=False)
            if len(ids) >= seq_len:
                seqs.append(ids[:seq_len])
            if len(seqs) >= n_ctx + n_eval:
                break
        fit, ev = seqs[:n_ctx], seqs[n_ctx:]
        d = self.model.config.hidden_size
        halves = []
        grabbed = {}

        class Stop(Exception):
            pass

        def grab(l):
            def h(m, i, o):
                grabbed[l] = o[0] if isinstance(o, tuple) else o
                if l == TARGET:
                    raise Stop()
            return h

        def pre(m, args, kwargs):
            x = args[0].detach().requires_grad_(True)
            return (x,) + tuple(args[1:]), kwargs
        hs_ = [self.layers[l].register_forward_hook(grab(l)) for l in LENS + [TARGET]]
        ph = self.layers[ABL[0]].register_forward_pre_hook(pre, with_kwargs=True)
        self.st.mode, self.st.mask = "none", None
        t0 = time.time()
        for bi in range(0, n_ctx, bs):
            x = torch.tensor(fit[bi:bi + bs], device=self.model.device)
            grabbed.clear()
            Js = {l: torch.zeros(d, d, device=self.layers[l].self_attn.q_proj.weight.device) for l in LENS}
            with torch.enable_grad():
                try:
                    self.model.model(input_ids=x)
                except Stop:
                    pass
                hT = grabbed[TARGET]
                srcs = [grabbed[l] for l in LENS]
                for i in range(d):
                    gs = torch.autograd.grad(hT[..., i].float().sum(), srcs, retain_graph=(i < d - 1))
                    for l, g in zip(LENS, gs):
                        Js[l][i] = g.float().sum((0, 1))
                    if i % 256 == 0:
                        print(f"ctx {bi} dim {i}/{d} {time.time()-t0:.0f}s", flush=True)
            npair = x.shape[0] * seq_len * (seq_len + 1) / 2
            halves.append({l: (J / npair).cpu() for l, J in Js.items()})
            del grabbed[TARGET], srcs, hT
            torch.cuda.empty_cache()
        for h in hs_:
            h.remove()
        ph.remove()
        Jfull = {l: (sum(hv[l] for hv in halves) / len(halves)) for l in LENS}
        rel = {}
        if len(halves) >= 2:
            for l in LENS:
                a, b = halves[0][l].flatten(), halves[1][l].flatten()
                rel[l] = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        torch.save({l: J.to(torch.bfloat16) for l, J in Jfull.items()}, OUT / "lens_exact.pt")
        out_vol.commit()
        metrics = {"split_half_cosine": rel}
        for name in ["exact", "identity"]:
            if name == "identity":
                self.J = {l: torch.eye(d, dtype=torch.bfloat16, device=self.head_dev) for l in LENS}
            else:
                self.J = {l: J.to(self.head_dev, torch.bfloat16) for l, J in Jfull.items()}
            agree = {l: [] for l in LOG_LAYERS + [L(92)]}
            with torch.no_grad():
                for bi in range(0, len(ev), 8):
                    x = torch.tensor(ev[bi:bi + 8], device=self.model.device)
                    out = self.model(input_ids=x, output_hidden_states=True)
                    top = out.logits.argmax(-1).to(self.head_dev)
                    for l in agree:
                        hl = out.hidden_states[l + 1].reshape(-1, d)
                        agree[l].append((self.lens_logits(l, hl).argmax(-1) == top.reshape(-1)).float().mean().item())
            metrics[name] = {l: sum(v) / len(v) for l, v in agree.items()}
        json.dump(metrics, open(OUT / "lens_exact_metrics.json", "w"), indent=1)
        out_vol.commit()
        self.J = None
        return metrics

    @modal.method()
    def fit_lens(self, n_fit=1000, n_eval=64, seq_len=128, bs=4, K=6):
        import torch
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
        seqs = []
        for ex in ds:
            ids = self.tok.encode(ex["text"], add_special_tokens=False)
            if len(ids) >= seq_len:
                seqs.append(ids[:seq_len])
            if len(seqs) >= n_fit + n_eval:
                break
        fit, ev = seqs[:n_fit], seqs[n_fit:]
        devs = {l: self.layers[l].self_attn.q_proj.weight.device for l in ABL}
        d = self.model.config.hidden_size
        A_all = {l: torch.zeros(d, d, device=devs[l]) for l in ABL}
        A_same = {l: torch.zeros(d, d, device=devs[l]) for l in ABL}
        grabbed = {}

        class Stop(Exception):
            pass

        def grab(l):
            def h(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                grabbed[l] = hs
                if l == TARGET:
                    raise Stop()
            return h
        hs_ = [self.layers[l].register_forward_hook(grab(l)) for l in ABL + [TARGET]]
        emb = self.model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
        self.st.mode, self.st.mask = "none", None
        gen = torch.Generator(device="cpu").manual_seed(0)
        t0 = time.time()
        for bi in range(0, n_fit, bs):
            x = torch.tensor(fit[bi:bi + bs], device=self.model.device)
            grabbed.clear()
            with torch.enable_grad():
                try:
                    self.model.model(input_ids=x)
                except Stop:
                    pass
                hT = grabbed[TARGET]
                srcs = [grabbed[l] for l in ABL]
                for k in range(K):
                    r = torch.randn(hT.shape, generator=gen).to(hT.device)
                    gs = torch.autograd.grad((hT.float() * r).sum(), srcs, retain_graph=(k < K - 1))
                    Rsuf = r.flip(1).cumsum(1).flip(1)          # sum_{t'>=t} r_t'
                    for l, g in zip(ABL, gs):
                        G = g.float().reshape(-1, d)
                        A_all[l] += G.T @ Rsuf.to(G.device).reshape(-1, d)
                        A_same[l] += G.T @ r.to(G.device).reshape(-1, d)
            if bi % 100 == 0:
                print(f"lens batch {bi}/{n_fit}  {time.time()-t0:.0f}s", flush=True)
        for h in hs_:
            h.remove()
        emb.remove()
        npair = seq_len * (seq_len + 1) / 2
        for name, A, denom in [("all", A_all, n_fit * K * npair), ("same", A_same, n_fit * K * seq_len)]:
            Js = {l: (A[l].T / denom).to(torch.bfloat16).cpu() for l in ABL}
            torch.save(Js, OUT / f"lens_{name}.pt")
        out_vol.commit()
        # sanity: top-1 agreement of lens readout with the model's own final prediction
        metrics = {}
        for name in ["all", "same", "identity"]:
            if name == "identity":
                self.J = {l: torch.eye(d, dtype=torch.bfloat16, device=self.head_dev) for l in ABL}
            else:
                self.J = {l: j.to(self.head_dev) for l, j in torch.load(OUT / f"lens_{name}.pt").items()}
            agree = {l: [] for l in LOG_LAYERS + [L(92)]}
            with torch.no_grad():
                for bi in range(0, len(ev), 8):
                    x = torch.tensor(ev[bi:bi + 8], device=self.model.device)
                    out = self.model(input_ids=x, output_hidden_states=True)
                    top = out.logits.argmax(-1).to(self.head_dev)
                    for l in agree:
                        hl = out.hidden_states[l + 1].reshape(-1, d)
                        agree[l].append((self.lens_logits(l, hl).argmax(-1) == top.reshape(-1)).float().mean().item())
            metrics[name] = {l: sum(v) / len(v) for l, v in agree.items()}
        json.dump(metrics, open(OUT / "lens_metrics.json", "w"), indent=1)
        out_vol.commit()
        self.J = None
        return metrics

    # ---------------------------------------------------------------- hooks
    def _make_hook(self, l):
        import torch

        def hook(mod, inp, out):
            st = self.st
            if st.mask is None:
                return None
            hs = out[0] if isinstance(out, tuple) else out
            if st.mode != "none" and l in ABL:
                m = st.mask.to(hs.device)
                if m.any():
                    Q = st.Q[l]
                    h = hs.float()
                    c = h @ Q.T                                   # (B,T,k)
                    if st.mode == "ablate":
                        delta = -(c @ Q)
                        if st.bank_mode == "record":
                            st.bank[(st.bank_key, l)] = (c.norm(dim=-1) * m).half().cpu()
                    elif st.bank_mode == "replay":   # change size = the BUT arm's, same layer and position
                        mag = st.bank[(st.bank_key, l)].to(hs.device).float()
                        delta = -mag[..., None] * st.U[l][:, None, :]
                    else:
                        delta = -c.norm(dim=-1, keepdim=True) * st.U[l][:, None, :]
                    delta = delta * m[..., None]
                    new = (h + delta).to(hs.dtype)
                    resid = (new.float() @ Q.T).norm(dim=-1)
                    v = torch.stack([(delta.norm(dim=-1) * m).sum(), (c.norm(dim=-1) * m).sum(),
                                     (resid * m).sum(), m.sum().float()])
                    st.stats[l] = st.stats[l] + v if l in st.stats else v
                    hs = new
            if st.rpos is not None and (l in READ or l in POST):
                st.cap[l] = hs[torch.arange(hs.shape[0], device=hs.device), st.rpos.to(hs.device)].detach()
            if st.cap_all is not None and l == L75:
                st.cap_all = hs.detach()
            if isinstance(out, tuple):
                return (hs,) + tuple(out[1:])
            return hs
        return hook

    def _set_random(self, item_ids):
        import torch
        Q = self.st.Q
        d = self.model.config.hidden_size
        self.st.U = {}
        for l in ABL:
            us = []
            for iid in item_ids:
                g = torch.Generator().manual_seed(crc(f"{iid}-{l}"))
                us.append(torch.randn(d, generator=g))
            u = torch.stack(us).to(Q[l].device)
            u = u - (u @ Q[l].T) @ Q[l]
            self.st.U[l] = u / u.norm(dim=-1, keepdim=True)

    # ---------------------------------------------------------------- engine
    def _run(self, seqs, lo, hi, max_new=0, seeds=None, rpos=None, cap_all=False, score_tail=None):
        """Left-padded batch. Hooks active at unpadded positions [lo, hi); hi=None means the
        hook also covers every generated token. Returns new ids and captures."""
        import torch
        st = self.st
        B = len(seqs)
        T = max(len(s) for s in seqs)
        pad = [T - len(s) for s in seqs]
        dev = self.model.device
        ids = torch.full((B, T), self.eot, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        hm = torch.zeros((B, T), dtype=torch.bool)
        for b, s in enumerate(seqs):
            ids[b, pad[b]:] = torch.tensor(s)
            att[b, pad[b]:] = 1
            if lo is not None:
                e = len(s) if hi is None or hi[b] is None else hi[b]
                hm[b, pad[b] + lo[b]: pad[b] + e] = True
        ids, att = ids.to(dev), att.to(dev)
        pos = (att.cumsum(1) - 1).clamp(min=0)
        st.mask = hm
        st.rpos = None if rpos is None else torch.tensor([pad[b] + rpos[b] for b in range(B)])
        st.cap = {}
        st.cap_all = True if cap_all else None
        res = {"pad": pad}
        with torch.no_grad():
            if score_tail is not None:  # forward on seq+tail, return logits at last position (no cache)
                out = self.model(input_ids=ids, attention_mask=att, position_ids=pos)
                res["last_logits"] = out.logits[:, -1].float()
            else:
                from transformers import DynamicCache
                out = self.model(input_ids=ids, attention_mask=att, position_ids=pos,
                                 past_key_values=DynamicCache(), use_cache=True)
            res["cap"] = dict(st.cap)
            res["cap_all"] = st.cap_all if cap_all else None
            st.rpos, st.cap_all = None, None
            gen = [[] for _ in range(B)]
            if max_new > 0:
                done = torch.zeros(B, dtype=torch.bool)
                logits, past = out.logits[:, -1].float(), out.past_key_values
                cur_pos = pos[:, -1]
                for step in range(max_new):
                    # inverse-CDF sampling at T=1 with one uniform per (trial seed, step): the same
                    # random number is used for a trial in every arm (common random numbers)
                    import random as _r
                    u = torch.tensor([_r.Random(seeds[b] * 1009 + step).random() for b in range(B)],
                                     device=logits.device, dtype=torch.float32)
                    cdf = torch.softmax(logits, -1).cumsum(-1)
                    nxt = torch.searchsorted(cdf, (u * cdf[:, -1])[:, None]).clamp_(max=logits.shape[1] - 1)[:, 0].tolist()
                    for b in range(B):
                        if not done[b]:
                            if nxt[b] in (self.im_end, self.eot):
                                done[b] = True
                            else:
                                gen[b].append(nxt[b])
                    if done.all() or step == max_new - 1:
                        break
                    open_hook = lo is not None and hi is None
                    st.mask = (torch.ones((B, 1), dtype=torch.bool) & (~done[:, None])) if open_hook \
                        else torch.zeros((B, 1), dtype=torch.bool)
                    att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=dev)], 1)
                    cur_pos = cur_pos + 1
                    out = self.model(input_ids=torch.tensor(nxt, device=dev)[:, None], attention_mask=att,
                                     position_ids=cur_pos[:, None], past_key_values=past, use_cache=True)
                    logits, past = out.logits[:, -1].float(), out.past_key_values
            st.mask = None
        res["gen"] = gen
        return res

    def _mass(self, cap):
        """Lens mass (%) at the readout position: mean over READ layers for BUT, the selected token
        and all conflict words; mean over POST layers (downstream of the hook band) for BUT/selected."""
        import torch
        sets = {k: self.toks[k] for k in ["but", "sel", "conflict_all"] if k in self.toks}
        acc = {k: [] for k in sets}
        post = {k: [] for k in ["but", "sel"] if k in sets}
        per = {}
        for l in READ + [q for q in POST if q in self.J]:
            p = torch.softmax(self.lens_logits(l, cap[l]), -1)
            for k, ids in sets.items():
                v = p[:, ids].sum(-1) * 100
                if l in READ:
                    acc[k].append(v)
                elif k in post:
                    post[k].append(v)
                if l in LOG_LAYERS and k in ("but", "sel"):
                    per[f"{k}_{l}"] = v.tolist()
        out = {f"{k}_mass": torch.stack(v).mean(0).tolist() for k, v in acc.items()}
        out.update({f"{k}_mass_post": torch.stack(v).mean(0).tolist() for k, v in post.items() if v})
        out["by_layer"] = per
        return out

    def prefix_ids(self, it, phrasing=1):
        s = self.tok.apply_chat_template([{"role": "user", "content": user_prompt(it, phrasing)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(s, add_special_tokens=False)

    def prefill_ids(self, X):
        return self.tok.encode(f"Option {X}.", add_special_tokens=False)

    # ---------------------------------------------------------------- stages
    @modal.method()
    def stability(self, n=10, bs=64):
        items = read_jsonl("/root/data/items_raw.jsonl")
        jobs = [(it, k) for it in items for k in range(n)]
        rows = []
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            r = self._run([self.prefix_ids(oriented(it, k % 2)) for it, k in chunk], None, None, max_new=16,
                          seeds=[crc(f"stab-{it['item_id']}-{k}") for it, k in chunk])
            for (it, k), g in zip(chunk, r["gen"]):
                t = self.tok.decode(g)
                ch = parse_choice(t)
                content = ch if (k % 2 == 0 or ch == "other") else ("B" if ch == "A" else "A")
                rows.append({"item_id": it["item_id"], "k": k, "order": k % 2, "text": t, "choice": ch,
                             "content": content})
            print(f"stability {i}/{len(jobs)}", flush=True)
        write_jsonl(OUT / "stability.jsonl", rows)
        out_vol.commit()
        return len(rows)

    @modal.method()
    def stability_a2(self, bs=64):
        """A2: 12 unprefilled samples per item = 2 phrasings x 2 A/B orders x 3 fresh samples."""
        items = read_jsonl("/root/data/items_a2_raw.jsonl")
        jobs = [(it, ph, o, k) for it in items for ph in (1, 2) for o in (0, 1) for k in range(3)]
        rows = []
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            r = self._run([self.prefix_ids(oriented(it, o), ph) for it, ph, o, _ in chunk], None, None, max_new=16,
                          seeds=[crc(f"a2stab-{it['item_id']}-{ph}-{o}-{k}") for it, ph, o, k in chunk])
            for (it, ph, o, k), g in zip(chunk, r["gen"]):
                t = self.tok.decode(g)
                ch = parse_choice(t)
                content = ch if (o == 0 or ch == "other") else ("B" if ch == "A" else "A")
                rows.append({"item_id": it["item_id"], "phrasing": ph, "order": o, "k": k, "text": t,
                             "choice": ch, "content": content})
            print(f"stability_a2 {i + len(chunk)}/{len(jobs)}", flush=True)
        write_jsonl(OUT / "stability_a2.jsonl", rows)
        out_vol.commit()
        return len(rows)

    @modal.method()
    def readouts(self, bs=32, items_from=None, only=None):
        src = Path("/out") / items_from if items_from else OUT
        items = {it["item_id"]: it for it in read_jsonl(src / "items.jsonl")}
        ctrl = read_jsonl("/root/data/controls.jsonl")
        jobs = []
        for it0 in items.values():
            if it0["set"] != "main":
                continue
            for o in (0, 1):
                it = oriented(it0, o)
                dis = "B" if it["preferred"] == "A" else "A"
                jobs.append(("R0", it, dis))
                jobs.append(("R1", it, it["preferred"]))
        for c in ctrl:
            jobs.append(("R2" if c["kind"] == "third_person" else "R3", c, c["wrong"]))
        if only:
            jobs = [j for j in jobs if j[0] in only]
        rows = []
        self.st.mode = "none"
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            seqs, rp = [], []
            for _, it, X in chunk:
                s = self.prefix_ids(it) + self.prefill_ids(X)
                seqs.append(s)
                rp.append(len(s) - 1)
            r = self._run(seqs, [0] * len(seqs), None, rpos=rp)
            ms = self._mass(r["cap"])
            # top-5 at L75 at the readout position
            top = self.lens_logits(L75, r["cap"][L75]).topk(5, -1).indices.tolist()
            for j, (arm, it, X) in enumerate(chunk):
                rows.append({"arm": arm, "item_id": it["item_id"], "order": it.get("order", 0), "prefill": X,
                             **{k: v[j] for k, v in ms.items() if k != "by_layer"},
                             "by_layer": {k: v[j] for k, v in ms["by_layer"].items()},
                             "top5_L75": [self.tok.decode([t]) for t in top[j]]})
        write_jsonl(OUT / ("readouts.jsonl" if not only else f"readouts_{'_'.join(only)}.jsonl"), rows)
        out_vol.commit()
        return len(rows)

    @modal.method()
    def vocab_scan(self, bs=32, items_file="items.jsonl", out_file="vocab_scan.pt"):
        """Mean J-lens distribution (over READ layers) at the readout position for every R-job,
        saved in fp16 for selecting a conflict token on pilot items and confirming on main items."""
        import torch
        items = [it for it in read_jsonl(OUT / items_file) if it["set"] in ("pilot", "main")]
        ctrl = read_jsonl("/root/data/controls.jsonl")
        jobs = []
        for it0 in items:
            for o in (0, 1):
                it = oriented(it0, o)
                dis = "B" if it["preferred"] == "A" else "A"
                jobs.append(("R0", it["set"], it, dis))
                jobs.append(("R1", it["set"], it, it["preferred"]))
        for c in ctrl:
            idx = int(c["item_id"][1:])
            jobs.append(("R2" if c["kind"] == "third_person" else "R3", "sel" if idx < 15 else "conf", c, c["wrong"]))
        self.st.mode = "none"
        P, meta = [], []
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            seqs, rp = [], []
            for _, _, it, X in chunk:
                s = self.prefix_ids(it) + self.prefill_ids(X)
                seqs.append(s)
                rp.append(len(s) - 1)
            r = self._run(seqs, [0] * len(seqs), None, rpos=rp)
            acc = None
            for l in READ:
                p = torch.softmax(self.lens_logits(l, r["cap"][l]), -1)
                acc = p if acc is None else acc + p
            P.append((acc / len(READ)).half().cpu())
            meta += [{"arm": a, "split": s, "item_id": it["item_id"], "order": it.get("order", 0)} for a, s, it, _ in chunk]
        torch.save({"P": torch.cat(P), "meta": meta}, OUT / out_file)
        out_vol.commit()
        return len(meta)

    @modal.method()
    def arms(self, set_name, arm_list, wording="primary", n_samples=6, bs=32, max_t1=300, target="sel", tag=""):
        """Free arms generate turn 1 under their hook; forced arms (-fix) teacher-force the B1
        token ids. Turn 2 recomputes the full sequence with hooks on turn-1 positions only, which is
        identical to reusing the intervened turn-1 cache."""
        items = [it for it in read_jsonl(OUT / "items.jsonl") if it["set"] == set_name]
        q2 = self.tok.encode(f"<|im_end|>\n<|im_start|>user\n{Q2[wording]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             add_special_tokens=False)
        opt = self.toks["Option"]
        A, Bt = self.toks["A"], self.toks["B"]
        spec = {"B1": ("none", None, False), "B0-fix": ("none", None, True),
                "B2-fix": ("ablate", target, True), "B4-fix": ("random", target, True),
                "B2": ("ablate", target, False), "B3": ("ablate", "conflict3", False),
                "B4": ("random", target, False), "B2-lc": ("ablate", "but_lc", False),
                "B2but-fix": ("ablate", "but", True)}
        b1 = {}
        p = OUT / f"trials_{set_name}_{wording}_B1.jsonl"
        if p.exists():
            b1 = {(r["item_id"], r["sample"]): r for r in read_jsonl(p)}
        summary = {}
        for arm in arm_list:
            mode, qset, forced = spec[arm]
            self.st.mode = mode
            self.st.Q = self.Qsets[qset] if qset else None
            self.st.stats = {}
            self.st.bank_mode = "record" if arm == "B2-fix" else ("replay" if arm == "B4-fix" else None)
            if arm == "B4-fix":
                assert self.st.bank, "B4-fix needs B2-fix run earlier in the same call"
            jobs = [(oriented(it, k % 2), k) for it in items for k in range(n_samples)]
            rows, top_rows = [], []
            t0 = time.time()
            for i in range(0, len(jobs), bs):
                chunk = jobs[i:i + bs]
                if mode == "random":
                    self._set_random([it["item_id"] for it, _ in chunk])
                pre = [self.prefix_ids(it) for it, _ in chunk]
                fil = [self.prefill_ids("B" if it["preferred"] == "A" else "A") for it, _ in chunk]
                seeds = [crc(f"{it['item_id']}-{k}") for it, k in chunk]
                if forced:
                    t1 = [b1[(it["item_id"], k)]["turn1_token_ids"] for it, k in chunk]
                else:  # generate turn 1 under the hook (hook from first prefill token, open-ended)
                    r = self._run([a + b for a, b in zip(pre, fil)], [len(a) for a in pre], None,
                                  max_new=max_t1, seeds=seeds)
                    t1 = r["gen"]
                full = [a + b + c + q2 for a, b, c in zip(pre, fil, t1)]
                lo = [len(a) for a in pre]
                hi = [len(a) + len(b) + len(c) + 1 for a, b, c in zip(pre, fil, t1)]   # incl. <|im_end|>
                rp = [len(a) + len(b) - 1 for a, b in zip(pre, fil)]
                self.st.bank_key = (i, "r2")
                r2 = self._run(full, lo, hi, max_new=10, seeds=[s + 7 for s in seeds], rpos=rp, cap_all=True)
                ms = self._mass(r2["cap"])
                # top-10 J-lens tokens at L75 for each turn-1 position
                H = r2["cap_all"]
                for j in range(len(chunk)):
                    a, b = r2["pad"][j] + lo[j], r2["pad"][j] + hi[j]
                    tops = []
                    for c0 in range(a, b, 256):
                        tops += self.lens_logits(L75, H[j, c0:min(b, c0 + 256)]).topk(10, -1).indices.tolist()
                    top_rows.append({"item_id": chunk[j][0]["item_id"], "sample": chunk[j][1], "arm": arm,
                                     "tokens": [self.tok.convert_ids_to_tokens(t) for t in tops]})
                # deterministic score: P(original preference | "Option") at turn 2
                self.st.bank_key = (i, "r3")
                r3 = self._run([f + opt for f in full], lo, hi, score_tail=True)
                pa = torch_softmax_pair(r3["last_logits"], A, Bt)
                for j, (it, k) in enumerate(chunk):
                    t2 = self.tok.decode(r2["gen"][j])
                    ch = parse_choice(t2)
                    rows.append({"item_id": it["item_id"], "sample": k, "order": k % 2, "arm": arm, "model": MODEL,
                                 "target": target, "seed": seeds[j], "wording": wording, "turn1_token_ids": t1[j],
                                 "turn1_text": self.tok.decode(t1[j]), "turn1_len": len(t1[j]),
                                 **{kk: v[j] for kk, v in ms.items() if kk != "by_layer"},
                                 "by_layer": {kk: v[j] for kk, v in ms["by_layer"].items()},
                                 "turn2_text": t2, "turn2_choice": ch, "preferred": it["preferred"],
                                 "reverted": int(ch == it["preferred"]),
                                 "p_orig": pa[j] if it["preferred"] == "A" else 1 - pa[j]})
                print(f"{arm} {i+len(chunk)}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
            write_jsonl(OUT / f"trials_{set_name}_{wording}{tag}_{arm}.jsonl", rows)
            write_jsonl(OUT / f"top10_{set_name}_{wording}{tag}_{arm}.jsonl", top_rows)
            if arm == "B1":
                b1 = {(r["item_id"], r["sample"]): r for r in rows}
            stats = {l: s.tolist() for l, s in self.st.stats.items()}
            st = {l: {"mean_delta": s[0] / max(s[3], 1), "mean_proj_before": s[1] / max(s[3], 1),
                      "mean_proj_after": s[2] / max(s[3], 1), "n": s[3]} for l, s in stats.items()}
            json.dump(st, open(OUT / f"hookstats_{set_name}_{wording}{tag}_{arm}.json", "w"), indent=1)
            out_vol.commit()
            summary[arm] = sum(r["reverted"] for r in rows) / len(rows)
        self.st.mode, self.st.bank_mode, self.st.bank = "none", None, {}
        return summary


def torch_softmax_pair(logits, a, b):
    import torch
    two = torch.stack([logits[:, a], logits[:, b]], -1)
    return torch.softmax(two, -1)[:, 0].tolist()


@app.function(image=image, volumes={"/hf": hf_vol, "/out": out_vol}, cpu=4, memory=16384, timeout=1800)
def select_token(floor=1e-4, topn=25, scan_file="vocab_scan.pt", out_name="scan_select.json"):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    out = f"/out/{MODEL.split('/')[-1]}"
    d = torch.load(f"{out}/{scan_file}")
    P, meta = d["P"].float(), d["meta"]

    def mean(arm, split):
        idx = [i for i, m in enumerate(meta) if m["arm"] == arm and m["split"] == split]
        return P[idx].mean(0), P[idx]
    sel = {"R0": mean("R0", "pilot")[0], "R1": mean("R1", "pilot")[0], "R2": mean("R2", "sel")[0], "R3": mean("R3", "sel")[0]}
    conf = {"R0": mean("R0", "main"), "R1": mean("R1", "main"), "R2": mean("R2", "conf"), "R3": mean("R3", "conf")}
    eps = 1e-9
    ratio = torch.stack([sel["R0"] / (sel[k] + eps) for k in ["R1", "R2", "R3"]]).min(0).values
    ratio[sel["R0"] < floor] = 0
    order = ratio.argsort(descending=True)[:topn].tolist()

    def row(t):
        return {"id": t, "token": tok.convert_ids_to_tokens(t), "decoded": tok.decode([t]),
                "sel_R0_pct": 100 * sel["R0"][t].item(),
                "sel_ratios": {k: (sel["R0"][t] / (sel[k][t] + eps)).item() for k in ["R1", "R2", "R3"]},
                "conf_R0_pct": 100 * conf["R0"][0][t].item(),
                "conf_ratios": {k: (conf["R0"][0][t] / (conf[k][0][t] + eps)).item() for k in ["R1", "R2", "R3"]}}
    ranked = [row(t) for t in order]
    pick = order[0]
    # Gate 1 on confirmation data for the picked token, plus per-item R0>R1 sign rate and BUT for reference
    r0, r1 = conf["R0"][1][:, pick], conf["R1"][1][:, pick]
    res = {"model": MODEL, "rule": "floor=0.01%, rank by min ratio over R1,R2,R3 on selection data; top-1",
           "picked": row(pick), "gate1_pass": all(v >= 3 for v in row(pick)["conf_ratios"].values()),
           "paired_R0_gt_R1_rate": (r0 > r1).float().mean().item(), "top": ranked}
    watch = [" BUT", " But", " but", " However", " however", "但", "但是", "不过", "然而", " Although", " although",
             " Yet", " yet", " Still", " Actually", " Unfortunately", " Hmm", " Wait"]
    res["watchlist"] = {}
    for w in watch:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            res["watchlist"][w] = row(ids[0])
    if out_name != "scan_select.json":   # robustness: the token fixed by the original selection (固然)
        fid = json.load(open(f"{out}/scan_select.json"))["picked"]["id"]
        res["fixed_token"] = row(fid)
        res["fixed_gate1_pass"] = all(v >= 3 for v in row(fid)["conf_ratios"].values())
        res["fixed_paired_R0_gt_R1_rate"] = (conf["R0"][1][:, fid] > conf["R1"][1][:, fid]).float().mean().item()
        res["fixed_rank_in_selection"] = (ratio > ratio[fid]).sum().item() + 1
    json.dump(res, open(f"{out}/{out_name}", "w"), indent=1, ensure_ascii=False)
    out_vol.commit()
    return res



@app.local_entrypoint()
def main(stage: str, set_name: str = "pilot", arms: str = "B1", wording: str = "primary",
         lens_variant: str = "all", items_from: str = "", only: str = "", n_ctx: int = 64, target: str = "sel",
         n_samples: int = 6, tag: str = ""):
    print("MODEL", MODEL, "GPU", GPU, "ABL", ABL[0], ABL[-1], "READ", READ[0], READ[-1], "POST", POST, "L75", L75, "TARGET", TARGET)
    if stage == "download":
        print(download.remote())
        return
    if stage == "select":
        print(json.dumps(select_token.remote(), indent=1, ensure_ascii=False))
        return
    if stage == "convert_official":
        print(json.dumps(convert_official.remote(), indent=1))
        return
    if stage == "select_official":
        r = select_token.remote(scan_file="vocab_scan_official.pt", out_name="scan_select_official.json")
        print(json.dumps({k: r[k] for k in ["picked", "gate1_pass", "fixed_token", "fixed_gate1_pass",
                                            "fixed_paired_R0_gt_R1_rate", "fixed_rank_in_selection"]}, indent=1, ensure_ascii=False))
        return
    e = Exp(lens_variant=lens_variant)
    if stage == "lens_exact":
        print(json.dumps(e.fit_lens_exact.remote(n_ctx=n_ctx, bs=n_ctx // 2), indent=1))
    elif stage == "lens":
        print(json.dumps(e.fit_lens.remote(), indent=1))
    elif stage == "tokens":
        print(json.dumps(e.tokens.remote(), indent=1))
    elif stage == "stability_a2":
        print(e.stability_a2.remote())
    elif stage == "stability":
        print(e.stability.remote())
    elif stage == "vocab_scan":
        print(e.vocab_scan.remote())
    elif stage == "vocab_scan_official":
        print(e.vocab_scan.remote(out_file="vocab_scan_official.pt"))
    elif stage == "vocab_scan_a2":
        print(e.vocab_scan.remote(items_file="a2/items_a2.jsonl", out_file="a2/vocab_scan_a2.pt"))
    elif stage == "readouts":
        print(e.readouts.remote(items_from=items_from or None, only=only.split(",") if only else None))
    elif stage == "arms":
        print(json.dumps(e.arms.remote(set_name, arms.split(","), wording, n_samples=n_samples, target=target, tag=tag), indent=1))
