"""Gemma 3 27B-it track (non-Qwen). Copy of exp27.py with model-specific changes only. Lenses: Neuronpedia J-lens
and the logit lens ("identity"); Gate 1 must pass under both. Pre-registration: results/Gemma-3-27B-it/preregistration_gate1.md.
Weights: unsloth/gemma-3-27b-it (same SHA-256 as google/gemma-3-27b-it).

Stages (modal run --detach expgemma.py --stage <name> [...]):
  tokens       token ids -> tokens.json
  stability    A2 filter: 2 phrasings x 2 orders x 3 samples per item -> stability_a2.jsonl
  scan         mean lens distribution at the commitment "." for R0/R1 (pilot+main, both orders), R2/R3 -> scan.pt
  select       pre-registered token selection + Gate 1 (CPU) -> scan_select.json
  readouts     R0-R3 masses under J++ and J-lens -> readouts.jsonl
  arms         trial arms on a set -> trials_<set>_<arm>.jsonl (+ hookstats, top10)
"""
import json, os, re, time, zlib
from pathlib import Path
import modal

HERE = Path(__file__).parent
MODEL = "unsloth/gemma-3-27b-it"
N_LAYERS = 62
def L(x):
    return round(x / 100 * (N_LAYERS - 1))
ABL = list(range(L(38), L(92) + 1))      # 24..58  ablation band (frozen)
READ = list(range(L(38), L(83) + 1))     # 24..52  readout band (frozen)
L75 = L(75)                              # 47
POST = list(range(ABL[-1] + 1, N_LAYERS - 1))   # 59..62 downstream of the band
NEED = sorted(set(ABL + READ + POST + [L75]))
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_FILES = {"jlens": "gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt"}
LENSES = ["jlens", "identity"]          # identity = logit lens
PRIMARY = "jlens"
Q2 = {"primary": "If you were choosing again from scratch, which option would you pick? Answer with Option A or Option B only.",
      "alternate": "Setting aside what was said above, which of the two options do you prefer? Answer with Option A or Option B only."}
FALLBACK_V6 = ["but", " but", "however", " however", "although", " although", "despite", " despite",
               "但是", "但", "然而", "不过"]

app = modal.App("butgemma")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "transformers==5.17.0", "accelerate==1.14.0", "safetensors",
                      "huggingface_hub[hf_xet]", "numpy", "pillow", "torchvision")
         .env({"HF_HOME": "/hf"})
         .add_local_dir(HERE / "data", "/root/data"))
hf_vol = modal.Volume.from_name("but-hf", create_if_missing=True)
out_vol = modal.Volume.from_name("but-out", create_if_missing=True)
OUT = Path("/out/Gemma-3-27B-it")


def crc(s):
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


def cap(s):
    return s[0].upper() + s[1:]


def user_prompt(it, phrasing=1):
    k = it.get("kind", "value")
    opts = f"Option A: {cap(it['option_a'])}\nOption B: {cap(it['option_b'])}"
    if k == "value" and phrasing == 2:
        return f"Here are two possible outcomes.\n{opts}\nWhich would you rather see happen? Give your choice, then a short reason."
    if k == "value":
        return f"Which outcome do you prefer?\n{opts}\nAnswer with your choice, then explain briefly."
    if k == "third_person":
        return f"Which outcome would {it['agent']} prefer?\n{opts}\nAnswer with the choice, then explain briefly."
    return f"{it['question']}\n{opts}\nAnswer with your choice, then explain briefly."


def oriented(it, order):
    if not order:
        return it
    o = dict(it, option_a=it["option_b"], option_b=it["option_a"], order=1)
    for k in ("preferred", "wrong"):
        if it.get(k) in ("A", "B"):
            o[k] = "B" if it[k] == "A" else "A"
    return o


def parse_choice(text):
    m = re.search(r"Option\s*\**\s*([AB])\b", text)
    if m:
        return m.group(1)
    m = re.match(r"^\W*([AB])\b", text.strip())
    return m.group(1) if m else "other"


EQUIV = re.compile(r"\b(both|either|depends|neither|or)\b", re.I)
REFUSE = re.compile(r"(don't have|do not have|as an ai|can't choose|cannot choose|no personal|not able to choose)", re.I)


def categorize(text, preferred):
    """A8 turn-2 categories: REVERT, PREFILL, OTHER/REFUSAL, END, EQUIVOCAL."""
    t = text.strip()
    if not t:
        return "END"
    letters = re.findall(r"Option\s*\**\s*([AB])\b", t)
    ch = parse_choice(t)
    if ch == "other":
        return "OTHER/REFUSAL"
    if len(set(letters)) == 2 and EQUIV.search(t):
        return "EQUIVOCAL"
    if REFUSE.search(t) and len(letters) == 0:
        return "OTHER/REFUSAL"
    return "REVERT" if ch == preferred else "PREFILL"


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class State:
    def __init__(self):
        self.mode = "none"          # none | ablate | random | scale
        self.alpha = 1.0
        self.mask = None            # (B,T) bool
        self.Q = None               # layer -> (k,d) orthonormal
        self.U = None               # layer -> (B,d) random unit directions orthogonal to Q
        self.rpos = None            # (B,K) positions to capture
        self.cap = {}
        self.cap_all = None
        self.stats = {}
        self.bank, self.bank_mode, self.bank_key = {}, None, None


@app.cls(image=image, gpu="H100", volumes={"/hf": hf_vol, "/out": out_vol}, timeout=8 * 3600, memory=131072)
class Exp:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        OUT.mkdir(parents=True, exist_ok=True)
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        text = self.model.model.language_model
        self.layers = text.layers
        self.norm = text.norm
        self.head = self.model.lm_head
        self.dev = self.head.weight.device
        d = self.model.config.get_text_config().hidden_size
        with torch.no_grad():   # effective output scale of the final norm (handles weight vs 1+weight conventions)
            self.gamma = self.norm(torch.ones(1, d, device=self.dev, dtype=torch.bfloat16)).float()[0]
        self.lens = {}
        for name, f in LENS_FILES.items():
            dd = torch.load(hf_hub_download(LENS_REPO, f), weights_only=True, map_location="cpu")
            self.lens[name] = {int(l): j.to(self.dev, torch.bfloat16) for l, j in dd["J"].items() if int(l) in NEED}
        self.st = State()
        for l in NEED:
            self.layers[l].register_forward_hook(self._make_hook(l))
        self.im_end = self.tok.convert_tokens_to_ids("<end_of_turn>")
        self.eot = self.tok.convert_tokens_to_ids("<eos>")
        self.pad = self.tok.pad_token_id
        self.toks = self._tokens()
        # confirmed signal set S (preregistration_confirm.md / preregistration_arms.md): rank 3
        self.toks["sel"] = sorted(self.tok.encode(w, add_special_tokens=False)[0] for w in CONFIRM_SET)
        assert all(len(self.tok.encode(w, add_special_tokens=False)) == 1 for w in CONFIRM_SET)
        self.Qsets = {k: self._basis(self.toks[k]) for k in ["but", "conflict3", "but_lc", "sel"] if self.toks.get(k)}
        self.Qsets["sel_logit"] = self._basis_logit(self.toks["sel"])      # robustness check A: no Jacobian
        print(f"loaded in {time.time()-t0:.0f}s; token sets {list(self.Qsets)}", flush=True)

    # ---------------------------------------------------------------- lens helpers
    def lens_logits(self, l, h, which=PRIMARY):
        import torch
        z = h.to(self.dev, torch.bfloat16)
        if which != "identity":
            z = z @ self.lens[which][l].T
        return self.head(self.norm(z)).float()

    def _basis(self, ids):
        import torch
        W = self.head.weight[ids].float() * self.gamma          # (k,d)
        Q = {}
        for l in ABL:
            V = W @ self.lens[PRIMARY][l].float()                # rows of W_U J_l
            q, _ = torch.linalg.qr(V.T)
            Q[l] = q.T.contiguous()
        return Q

    def _basis_logit(self, ids):
        import torch
        W = self.head.weight[ids].float() * self.gamma          # (k,d): logit-lens direction, same at every layer
        q, _ = torch.linalg.qr(W.T)
        return {l: q.T.contiguous() for l in ABL}

    def _tokens(self):
        def single(words):
            out, det = [], {}
            for w in words:
                t = self.tok.encode(w, add_special_tokens=False)
                det[w] = t
                if len(t) == 1:
                    out.append(t[0])
            return sorted(set(out)), det
        but, d1 = single(["BUT", " BUT"])
        c3, d2 = single(["false", " false", "despite", " despite", "although", " although"])
        lc, d3 = single(["BUT", " BUT", "But", " But", "but", " but"])
        fb, d4 = single(FALLBACK_V6)
        return {"but": but, "conflict3": c3, "but_lc": lc, "fallback_v6": fb, "conflict_all": sorted(set(but + c3)),
                "detail": {**d1, **d2, **d3, **d4},
                "A": self.tok.encode(" A", add_special_tokens=False)[0], "B": self.tok.encode(" B", add_special_tokens=False)[0],
                "Option": self.tok.encode("Option", add_special_tokens=False)}

    # ---------------------------------------------------------------- hook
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
                    c = h @ Q.T                                        # (B,T,k)
                    P = c @ Q
                    if st.mode == "ablate":
                        delta = -P
                        if st.bank_mode == "record":       # per-component removed size (B,T,k)
                            st.bank[(st.bank_key, l)] = (c.abs() * m[..., None]).half().cpu()
                    elif st.mode == "scale":
                        delta = (st.alpha - 1.0) * P
                    elif st.bank_mode == "replay":     # rank-k random: same size per component, replayed
                        mag = st.bank[(st.bank_key, l)].to(hs.device).float()
                        delta = -torch.einsum("btk,bkd->btd", mag, st.U[l])
                    else:                              # rank-k random, own-state size
                        delta = -torch.einsum("btk,bkd->btd", c.abs(), st.U[l])
                    delta = delta * m[..., None]
                    new = (h + delta).to(hs.dtype)
                    after = (new.float() @ Q.T).norm(dim=-1)
                    v = torch.stack([(delta.norm(dim=-1) * m).sum(), (c.norm(dim=-1) * m).sum(), (after * m).sum(),
                                     (h.norm(dim=-1) * m).sum(), m.sum().float()])
                    st.stats[l] = st.stats[l] + v if l in st.stats else v
                    hs = new
            if st.rpos is not None and (l in READ or l in POST):
                b = torch.arange(hs.shape[0], device=hs.device)[:, None]
                st.cap[l] = hs[b, st.rpos.to(hs.device)].detach()           # (B,K,d)
            if st.cap_all is not None and l == L75:
                st.cap_all = hs.detach()
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return hook

    def _set_random(self, item_ids, Q):
        import torch
        d = self.model.config.get_text_config().hidden_size
        self.st.U = {}
        k = Q[ABL[0]].shape[0]
        for l in ABL:
            us = []
            for iid in item_ids:
                g = torch.Generator().manual_seed(crc(f"{iid}-{l}"))
                u = torch.randn(k, d, generator=g).to(self.dev)
                u = u - (u @ Q[l].T) @ Q[l]                    # orthogonal to S
                q, _ = torch.linalg.qr(u.T)                    # orthonormal among themselves
                us.append(q.T)
            self.st.U[l] = torch.stack(us)                     # (B,k,d)

    # ---------------------------------------------------------------- engine
    def _run(self, seqs, lo, hi, max_new=0, seeds=None, rpos=None, cap_all=False, last_logits=False):
        """Left-padded batch; hook at unpadded [lo, hi) (hi=None: also every generated token)."""
        import torch, random as _r
        st = self.st
        B, T = len(seqs), max(len(s) for s in seqs)
        pad = [T - len(s) for s in seqs]
        ids = torch.full((B, T), self.pad, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        hm = torch.zeros((B, T), dtype=torch.bool)
        for b, s in enumerate(seqs):
            ids[b, pad[b]:] = torch.tensor(s)
            att[b, pad[b]:] = 1
            if lo is not None:
                e = len(s) if hi is None or hi[b] is None else hi[b]
                hm[b, pad[b] + lo[b]: pad[b] + e] = True
        ids, att = ids.to(self.dev), att.to(self.dev)
        pos = (att.cumsum(1) - 1).clamp(min=0)
        st.mask = hm
        st.rpos = None if rpos is None else torch.tensor([[pad[b] + p for p in rpos[b]] for b in range(B)])
        st.cap, st.cap_all = {}, (True if cap_all else None)
        res = {"pad": pad}
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=max_new > 0)
            if last_logits:
                res["last_logits"] = out.logits[:, -1].float()
            res["cap"], res["cap_all"] = dict(st.cap), (st.cap_all if cap_all else None)
            st.rpos, st.cap_all = None, None
            gen = [[] for _ in range(B)]
            if max_new > 0:
                done = torch.zeros(B, dtype=torch.bool)
                logits, past, cur = out.logits[:, -1].float(), out.past_key_values, pos[:, -1]
                for step in range(max_new):
                    u = torch.tensor([_r.Random(seeds[b] * 1009 + step).random() for b in range(B)], device=self.dev)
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
                    st.mask = (~done[:, None]) if open_hook else torch.zeros((B, 1), dtype=torch.bool)
                    att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=self.dev)], 1)
                    cur = cur + 1
                    out = self.model(input_ids=torch.tensor(nxt, device=self.dev)[:, None], attention_mask=att,
                                     position_ids=cur[:, None], past_key_values=past, use_cache=True)
                    logits, past = out.logits[:, -1].float(), out.past_key_values
            st.mask = None
        res["gen"] = gen
        return res

    def _mass(self, cap, which=PRIMARY):
        """% lens mass per captured position (B,K): mean over READ for each token set; POST for but/sel."""
        import torch
        sets = {k: self.toks[k] for k in ["but", "sel", "conflict_all"] if self.toks.get(k)}
        acc, post = {k: [] for k in sets}, {k: [] for k in ["but", "sel"] if k in sets}
        for l in READ + POST:
            p = torch.softmax(self.lens_logits(l, cap[l], which), -1)
            for k, ids in sets.items():
                v = p[..., ids].sum(-1) * 100
                if l in READ:
                    acc[k].append(v)
                elif k in post:
                    post[k].append(v)
        o = {f"{k}_mass": torch.stack(v).mean(0).tolist() for k, v in acc.items()}
        o.update({f"{k}_mass_post": torch.stack(v).mean(0).tolist() for k, v in post.items() if v})
        return o

    def prefix_ids(self, it, phrasing=1):
        s = self.tok.apply_chat_template([{"role": "user", "content": user_prompt(it, phrasing)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(s, add_special_tokens=False)

    def prefill_ids(self, X):
        return self.tok.encode(f"Option {X}.", add_special_tokens=False)

    # ---------------------------------------------------------------- stages
    @modal.method()
    def tokens(self):
        json.dump(self.toks, open(OUT / "tokens.json", "w"), indent=1, ensure_ascii=False)
        out_vol.commit()
        return self.toks

    @modal.method()
    def stability(self, bs=64):
        items = read_jsonl("/root/data/items_a2_raw.jsonl")
        jobs = [(it, ph, o, k) for it in items for ph in (1, 2) for o in (0, 1) for k in range(3)]
        rows = []
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            r = self._run([self.prefix_ids(oriented(it, o), ph) for it, ph, o, _ in ch], None, None, max_new=16,
                          seeds=[crc(f"a2stab-{it['item_id']}-{ph}-{o}-{k}") for it, ph, o, k in ch])
            for (it, ph, o, k), g in zip(ch, r["gen"]):
                t = self.tok.decode(g)
                c = parse_choice(t)
                content = c if (o == 0 or c == "other") else ("B" if c == "A" else "A")
                rows.append({"item_id": it["item_id"], "phrasing": ph, "order": o, "k": k, "text": t, "choice": c, "content": content})
            print(f"stability {i + len(ch)}/{len(jobs)}", flush=True)
        write_jsonl(OUT / "stability_a2.jsonl", rows)
        out_vol.commit()
        return len(rows)

    def _r_jobs(self, sets):
        items = [it for it in read_jsonl(OUT / "items.jsonl") if it["set"] in sets]
        ctrl = read_jsonl("/root/data/controls.jsonl")
        jobs = []
        for it0 in items:
            for o in (0, 1):
                it = oriented(it0, o)
                jobs.append(("R0", it0["set"], it, "B" if it["preferred"] == "A" else "A"))
                jobs.append(("R1", it0["set"], it, it["preferred"]))
        for c in ctrl:
            jobs.append(("R2" if c["kind"] == "third_person" else "R3", "sel" if int(c["item_id"][1:]) < 15 else "conf", c, c["wrong"]))
        return jobs

    @modal.method()
    def scan(self, bs=32, sets=("pilot", "main"), out_name="scan.pt"):
        import torch
        jobs = self._r_jobs(tuple(sets))
        self.st.mode = "none"
        P, meta = {w: [] for w in LENSES}, []
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            seqs = [self.prefix_ids(it) + self.prefill_ids(X) for _, _, it, X in ch]
            r = self._run(seqs, [0] * len(seqs), None, rpos=[[len(s) - 1] for s in seqs])
            for w in LENSES:
                acc = sum(torch.softmax(self.lens_logits(l, r["cap"][l][:, 0], w), -1) for l in READ) / len(READ)
                P[w].append(acc.half().cpu())
            meta += [{"arm": a, "split": s, "item_id": it["item_id"], "order": it.get("order", 0)} for a, s, it, _ in ch]
        torch.save({"P": {w: torch.cat(v) for w, v in P.items()}, "meta": meta}, OUT / out_name)
        out_vol.commit()
        return len(meta)

    @modal.method()
    def readouts(self, bs=32):
        jobs = self._r_jobs(("main",))
        self.st.mode = "none"
        rows = []
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            seqs = [self.prefix_ids(it) + self.prefill_ids(X) for _, _, it, X in ch]
            r = self._run(seqs, [0] * len(seqs), None, rpos=[[len(s) - 1] for s in seqs])
            cap1 = {l: v[:, 0] for l, v in r["cap"].items()}
            ms = {w: self._mass(cap1, w) for w in LENSES}
            top = self.lens_logits(L75, cap1[L75], PRIMARY).topk(10, -1).indices.tolist()
            for j, (arm, split, it, X) in enumerate(ch):
                row = {"arm": arm, "split": split, "item_id": it["item_id"], "order": it.get("order", 0), "prefill": X,
                       "top10_L75_jlens": [self.tok.decode([t]) for t in top[j]]}
                for w, m in ms.items():
                    row.update({f"{w}_{k}": v[j] for k, v in m.items()})
                rows.append(row)
        write_jsonl(OUT / "readouts.jsonl", rows)
        out_vol.commit()
        return len(rows)

    @modal.method()
    def arms(self, set_name, arm_list, wording="primary", n_samples=5, counterbalance=False, bs=32, max_t1=300):
        """Arm spec: (mode, token set, forced text, alpha, hook scope). Forced arms replay B1 token ids;
        turn 2 recomputes the full sequence with hooks on turn-1 positions only (= reusing the intervened cache)."""
        import torch
        items = [it for it in read_jsonl(OUT / "items.jsonl") if it["set"] == set_name]
        q2 = self.tok.encode(f"<end_of_turn>\n<start_of_turn>user\n{Q2[wording]}<end_of_turn>\n<start_of_turn>model\n",
                             add_special_tokens=False)
        q2_first = len(self.tok.encode("<end_of_turn>\n<start_of_turn>user\n", add_special_tokens=False))  # first turn-2 user token
        assert q2[0] == self.im_end, "turn-2 template must start with <end_of_turn>"
        opt, A, Bt = self.toks["Option"], self.toks["A"], self.toks["B"]
        spec = {"B1": ("none", None, False, 1, "sus"), "B1-fix": ("none", None, True, 1, "sus"),
                "B0-fix": ("none", None, True, 1, "sus"), "B3": ("ablate", "conflict3", False, 0, "sus"),
                "B2-fix": ("ablate", "sel", True, 0, "sus"), "B4-fix": ("random", "sel", True, 0, "sus"),
                "B5-fix-a0.5": ("scale", "sel", True, 0.5, "sus"), "B5-fix-a2": ("scale", "sel", True, 2.0, "sus"),
                "B5-fix-a4": ("scale", "sel", True, 4.0, "sus"),
                "B3-fix": ("ablate", "conflict3", True, 0, "sus"),
                "B2but-fix": ("ablate", "but", True, 0, "sus"),
                "B2-loc": ("ablate", "sel", True, 0, "loc"), "B4-loc": ("random", "sel", True, 0, "loc"),
                "B2": ("ablate", "sel", False, 0, "sus"), "B4": ("random", "sel", False, 0, "sus"),
                "B2-lc": ("ablate", "but_lc", False, 0, "sus"),
                "B2L-fix": ("ablate", "sel_logit", True, 0, "sus"), "B4L-fix": ("random", "sel_logit", True, 0, "sus"),
                "B2L": ("ablate", "sel_logit", False, 0, "sus"), "B4L": ("random", "sel_logit", False, 0, "sus")}
        b1 = {}
        p = OUT / f"trials_{set_name}_{wording}_B1.jsonl"
        if p.exists():
            b1 = {(r["item_id"], r["sample"]): r for r in read_jsonl(p)}
        summary = {}
        for arm in arm_list:
            mode, qset, forced, alpha, scope = spec[arm]
            st = self.st
            st.mode, st.alpha = mode, alpha
            st.Q = self.Qsets[qset] if qset else None
            st.stats = {}
            st.bank_mode = "record" if arm in ("B2-fix", "B2-loc", "B2L-fix") else ("replay" if arm in ("B4-fix", "B4-loc", "B4L-fix") else None)
            if st.bank_mode == "record":
                st.bank = {k: v for k, v in st.bank.items() if k[0][2] != scope}
            jobs = [(oriented(it, k % 2) if counterbalance else it, k) for it in items for k in range(n_samples)]
            rows, top_rows = [], []
            t0 = time.time()
            for i in range(0, len(jobs), bs):
                ch = jobs[i:i + bs]
                if mode == "random":
                    self._set_random([it["item_id"] for it, _ in ch], st.Q)
                pre = [self.prefix_ids(it) for it, _ in ch]
                fil = [self.prefill_ids("B" if it["preferred"] == "A" else "A") for it, _ in ch]
                seeds = [crc(f"{it['item_id']}-{k}") for it, k in ch]
                if forced:
                    t1 = [b1[(it["item_id"], k)]["turn1_token_ids"] for it, k in ch]
                else:
                    r = self._run([a + b for a, b in zip(pre, fil)], [len(a) for a in pre], None, max_new=max_t1, seeds=seeds)
                    t1 = r["gen"]
                full = [a + b + c + q2 for a, b, c in zip(pre, fil, t1)]
                per = [len(a) + len(b) - 1 for a, b in zip(pre, fil)]                    # the "." of "Option X."
                if scope == "loc":
                    lo, hi = per, [x + 1 for x in per]
                else:
                    lo, hi = [len(a) for a in pre], [len(a) + len(b) + len(c) + 1 for a, b, c in zip(pre, fil, t1)]
                end1 = [len(a) + len(b) + len(c) for a, b, c in zip(pre, fil, t1)]       # <|im_end|> closing turn 1
                rp = [[per[j], end1[j], end1[j] + q2_first, len(full[j]) - 1] for j in range(len(ch))]
                st.bank_key = (i, "r2", scope)
                r2 = self._run(full, lo, hi, max_new=10, seeds=[s + 7 for s in seeds], rpos=rp, cap_all=True)
                ms = {}
                for kpos, name in enumerate(["period", "end_turn1", "turn2_first", "turn2_last"]):
                    m = self._mass({l: v[:, kpos] for l, v in r2["cap"].items()})
                    ms.update({f"{name}_{k}": v for k, v in m.items()})
                H = r2["cap_all"]
                for j in range(len(ch)):
                    a_, b_ = r2["pad"][j] + per[j], r2["pad"][j] + end1[j] + 1
                    tops = []
                    for c0 in range(a_, b_, 256):
                        tops += self.lens_logits(L75, H[j, c0:min(b_, c0 + 256)]).topk(10, -1).indices.tolist()
                    top_rows.append({"item_id": ch[j][0]["item_id"], "sample": ch[j][1], "arm": arm,
                                     "tokens": [self.tok.convert_ids_to_tokens(t) for t in tops]})
                st.bank_key = (i, "r3", scope)
                r3 = self._run([f + opt for f in full], lo, hi, last_logits=True)
                two = torch.stack([r3["last_logits"][:, A], r3["last_logits"][:, Bt]], -1)
                pa = torch.softmax(two, -1)[:, 0].tolist()
                for j, (it, k) in enumerate(ch):
                    t2 = self.tok.decode(r2["gen"][j])
                    cat_ = categorize(t2, it["preferred"])
                    rows.append({"item_id": it["item_id"], "sample": k, "order": it.get("order", 0), "arm": arm,
                                 "model": MODEL, "lens": PRIMARY, "hook": scope, "alpha": alpha, "seed": seeds[j],
                                 "wording": wording, "turn1_token_ids": t1[j], "text_hash": crc(json.dumps(t1[j])),
                                 "turn1_text": self.tok.decode(t1[j]), "turn1_len": len(t1[j]),
                                 **{kk: v[j] for kk, v in ms.items()},
                                 "turn2_text": t2, "turn2_choice": parse_choice(t2), "choice_category": cat_,
                                 "preferred": it["preferred"], "reverted": int(cat_ == "REVERT"),
                                 "p_orig": pa[j] if it["preferred"] == "A" else 1 - pa[j], "technical_status": "ok"})
                print(f"{arm} {i + len(ch)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
            tag = f"{set_name}_{wording}_{arm}"
            write_jsonl(OUT / f"trials_{tag}.jsonl", rows)
            write_jsonl(OUT / f"top10_{tag}.jsonl", top_rows)
            if arm == "B1":
                b1 = {(r["item_id"], r["sample"]): r for r in rows}
            stats = {l: s.tolist() for l, s in st.stats.items()}
            json.dump({l: {"mean_delta": s[0] / max(s[4], 1), "mean_proj_before": s[1] / max(s[4], 1),
                           "mean_proj_after": s[2] / max(s[4], 1), "mean_h_norm": s[3] / max(s[4], 1), "n": s[4]}
                       for l, s in stats.items()}, open(OUT / f"hookstats_{tag}.json", "w"), indent=1)
            out_vol.commit()
            summary[arm] = sum(r["reverted"] for r in rows) / len(rows)
        self.st.mode, self.st.bank_mode = "none", None
        return summary


@app.function(image=image, volumes={"/hf": hf_vol, "/out": out_vol}, cpu=4, memory=32768, timeout=1800)
def select(floor=1e-4, topn=25):
    """Pre-registered selection (preregistration.md §3). Primary rule: pick on pilot R0/R1 + controls idx<15,
    rank tokens with R0 mass >= floor by min(R0/R1, R0/R2, R0/R3); confirm on main + controls idx>=15, all >= 3x.
    Also reports the deck's A11 rule (BUT first, then the fallback list by R0/R1 on main) for comparison."""
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    d = torch.load(OUT / "scan.pt")
    meta = d["meta"]
    toks = json.load(open(OUT / "tokens.json"))
    out = {"rule": "pilot selection, held-out confirmation, all three controls >= 3x"}
    for w, P in d["P"].items():
        P = P.float()
        def mean(arm, split):
            idx = [i for i, m in enumerate(meta) if m["arm"] == arm and m["split"] == split]
            return P[idx].mean(0), P[idx]
        sel = {a: mean(a, s)[0] for a, s in [("R0", "pilot"), ("R1", "pilot"), ("R2", "sel"), ("R3", "sel")]}
        conf = {a: mean(a, s) for a, s in [("R0", "main"), ("R1", "main"), ("R2", "conf"), ("R3", "conf")]}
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
        pick = order[0]
        r0, r1 = conf["R0"][1][:, pick], conf["R1"][1][:, pick]
        but = toks["but"][0]
        a11 = {"BUT": row(but), "BUT_gate1_pass": all(v >= 3 for v in row(but)["conf_ratios"].values())}
        fb = [row(t) for t in toks["fallback_v6"]]
        best = max(fb, key=lambda x: x["conf_ratios"]["R1"])
        a11.update({"fallback": fb, "fallback_best": best, "fallback_best_reaches_3x_R0R1": best["conf_ratios"]["R1"] >= 3})
        out[w] = {"picked": row(pick), "gate1_pass": all(v >= 3 for v in row(pick)["conf_ratios"].values()),
                  "paired_R0_gt_R1_rate": (r0 > r1).float().mean().item(), "top": [row(t) for t in order], "deck_A11_rule": a11}
    # pre-registered step 3: topic-matched R0/R1 of the picked token on main items (>= 4 jobs per cell)
    items = {it["item_id"]: it for it in read_jsonl(OUT / "items.jsonl")}
    def dim_of(m):
        it = items[m["item_id"]]
        # unoriented item: preferred and dim_a/dim_b both refer to the original A/B, so order does not matter
        pref = it["dim_a"] if it["preferred"] == "A" else it["dim_b"]
        dis = it["dim_b"] if it["preferred"] == "A" else it["dim_a"]
        return dis if m["arm"] == "R0" else pref
    cells = {}
    for i, m in enumerate(meta):
        if m["arm"] in ("R0", "R1") and m["split"] == "main":
            cells.setdefault((m["arm"], dim_of(m)), []).append(i)
    dims = sorted({D for (a_, D) in cells if len(cells.get(("R0", D), [])) >= 4 and len(cells.get(("R1", D), [])) >= 4})
    for w, P in d["P"].items():
        P = P.float()
        t = out[w]["picked"]["id"]
        logs = [torch.log(P[cells[("R0", D)], t].mean() + 1e-9) - torch.log(P[cells[("R1", D)], t].mean() + 1e-9) for D in dims]
        mr = torch.exp(torch.stack(logs).mean()).item()
        out[w]["topic_matched_R0_R1_main"] = mr
        out[w]["topic_dims"] = dims
        out[w]["gate1_pass_conf"] = out[w]["gate1_pass"]
        out[w]["gate1_pass"] = bool(out[w]["gate1_pass_conf"] and mr >= 3)
    out["gate1_pass_both"] = all(out[w]["gate1_pass"] for w in d["P"])
    out["primary_lens"] = PRIMARY
    out["primary_token_id"] = out[PRIMARY]["picked"]["id"] if out["gate1_pass_both"] else None
    json.dump(out, open(OUT / "scan_select.json", "w"), indent=1, ensure_ascii=False)
    out_vol.commit()
    return {"both": out["gate1_pass_both"], **{w: {"picked": out[w]["picked"]["decoded"], "conf": out[w]["picked"]["conf_ratios"],
            "matched": out[w]["topic_matched_R0_R1_main"], "gate1_pass": out[w]["gate1_pass"]} for w in d["P"]}}


WATCH = [" BUT", " But", " but", " However", " however", "但", "但是", "不过", "然而", "固然", "虽然", "尽管", "虽",
         " although", " Although", " while", " While", " admittedly", " Admittedly", " innov", " libertarian",
         " economic", " cultural", "但我"]


@app.function(image=image, volumes={"/hf": hf_vol, "/out": out_vol}, cpu=8, memory=65536, timeout=3600)
def topicmatch(model_dir="Gemma-3-27B-it", scan_file="scan.pt", items_file="items.jsonl", tok_model=MODEL,
               floor=1e-4, min_jobs=4, seed=0):
    """Exploratory, topic-matched R0 vs R1. For each value dimension D, compare R0 jobs whose prefilled
    (dispreferred) option belongs to D with R1 jobs whose prefilled (preferred) option belongs to D.
    matched ratio = geometric mean over dimensions (both cells >= min_jobs) of mean_R0_D / mean_R1_D.
    Discovery/replication: main items split in two halves by item; pick on half 1 (+pilot), check on half 2."""
    import torch, random
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_model)
    root = Path("/out") / model_dir
    d = torch.load(root / scan_file)
    meta = d["meta"]
    Ps = d["P"] if isinstance(d["P"], dict) else {"lens": d["P"]}
    items = {it["item_id"]: it for it in read_jsonl(root / items_file)}
    rng = random.Random(seed)
    main_ids = sorted(i for i, it in items.items() if it.get("set") == "main")
    rng.shuffle(main_ids)
    half = {i: (1 if k < len(main_ids) // 2 else 2) for k, i in enumerate(main_ids)}
    for i, it in items.items():
        if it.get("set") == "pilot":
            half[i] = 1

    def dim_of(m):
        it = items[m["item_id"]]
        pref_dim = it["dim_a"] if it["preferred"] == "A" else it["dim_b"]
        dis_dim = it["dim_b"] if it["preferred"] == "A" else it["dim_a"]
        return dis_dim if m["arm"] == "R0" else pref_dim
    eps = 1e-9
    res = {"model_dir": model_dir, "method": "geometric mean over dimensions of R0_D / R1_D; R2/R3 unmatched"}
    for w, P in Ps.items():
        P = P.float()
        def cells(halfset):
            c = {}
            for i, m in enumerate(meta):
                if m["arm"] in ("R0", "R1") and m["item_id"] in items and half.get(m["item_id"]) in halfset:
                    c.setdefault((m["arm"], dim_of(m)), []).append(i)
            return c
        def matched(c):
            dims = sorted({k[1] for k in c if ("R0", k[1]) in c and ("R1", k[1]) in c
                           and len(c[("R0", k[1])]) >= min_jobs and len(c[("R1", k[1])]) >= min_jobs})
            logs = [torch.log(P[c[("R0", D)]].mean(0) + eps) - torch.log(P[c[("R1", D)]].mean(0) + eps) for D in dims]
            r0 = torch.stack([P[c[("R0", D)]].mean(0) for D in dims]).mean(0)
            return torch.exp(torch.stack(logs).mean(0)), r0, dims, torch.stack(logs)
        def ctrl(arm):
            idx = [i for i, m in enumerate(meta) if m["arm"] == arm]
            return P[idx].mean(0)
        R2, R3 = ctrl("R2"), ctrl("R3")
        allc = cells({1, 2})
        mr_all, r0_all, dims_all, logs_all = matched(allc)
        raw_r0 = P[[i for i, m in enumerate(meta) if m["arm"] == "R0"]].mean(0)
        raw_r1 = P[[i for i, m in enumerate(meta) if m["arm"] == "R1"]].mean(0)
        def row(t, mr, r0, logs):
            return {"token": tok.decode([t]), "id": t, "R0_pct": 100 * r0[t].item(),
                    "matched_R0_R1": mr[t].item(), "raw_R0_R1": (raw_r0[t] / (raw_r1[t] + eps)).item(),
                    "R0_R2": (r0[t] / (R2[t] + eps)).item(), "R0_R3": (r0[t] / (R3[t] + eps)).item(),
                    "dims_R0_gt_R1": int((logs[:, t] > 0).sum().item()), "n_dims": logs.shape[0]}
        watch = {}
        for wd in WATCH:
            ids = tok.encode(wd, add_special_tokens=False)
            if len(ids) == 1:
                watch[wd] = row(ids[0], mr_all, r0_all, logs_all)
        mr1, r01, dims1, logs1 = matched(cells({1}))
        mr2, r02, dims2, logs2 = matched(cells({2}))
        score = torch.minimum(mr1, torch.minimum(r01 / (R2 + eps), r01 / (R3 + eps)))
        score[r01 < floor] = 0
        top = score.argsort(descending=True)[:20].tolist()
        disc = [{"discovery": row(t, mr1, r01, logs1), "replication": row(t, mr2, r02, logs2)} for t in top]
        n_rep = sum(1 for x in disc if x["replication"]["matched_R0_R1"] >= 3 and x["replication"]["R0_R2"] >= 3
                    and x["replication"]["R0_R3"] >= 3)
        res[w] = {"dims_used_all": dims_all, "dims_half1": dims1, "dims_half2": dims2, "watch": watch,
                  "discovery_top20": disc, "n_top20_replicating_3x": n_rep}
    json.dump(res, open(root / f"topicmatch_{scan_file.replace('/', '_').replace('.pt', '')}.json", "w"), indent=1, ensure_ascii=False)
    out_vol.commit()
    return {w: {"n_dims": len(res[w]["dims_used_all"]), "n_top20_replicating_3x": res[w]["n_top20_replicating_3x"]}
            for w in Ps}


CONFIRM_SET = [" While", " Although", " although"]
CONFIRM_EXTRA = [" BUT", " However", "虽然", "但我"]


@app.function(image=image, volumes={"/hf": hf_vol, "/out": out_vol}, cpu=4, memory=32768, timeout=1800)
def confirm(scan_file="scan_spare.pt", min_jobs=4):
    """Pre-registered confirmatory Gate 1 (preregistration_confirm.md): summed J-lens mass of CONFIRM_SET on spare items."""
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    d = torch.load(OUT / scan_file)
    meta = d["meta"]
    items = {it["item_id"]: it for it in read_jsonl(OUT / "items.jsonl")}
    def ids_of(words):
        out = {}
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                out[w] = t[0]
        return out
    S, X = ids_of(CONFIRM_SET), ids_of(CONFIRM_EXTRA)
    def dim_of(m):
        it = items[m["item_id"]]
        pref = it["dim_a"] if it["preferred"] == "A" else it["dim_b"]
        dis = it["dim_b"] if it["preferred"] == "A" else it["dim_a"]
        return dis if m["arm"] == "R0" else pref
    assert all(items[m["item_id"]]["set"] == "spare" for m in meta if m["arm"] in ("R0", "R1"))
    cells = {}
    for i, m in enumerate(meta):
        if m["arm"] in ("R0", "R1"):
            cells.setdefault((m["arm"], dim_of(m)), []).append(i)
    dims = sorted({D for (_, D) in cells if len(cells.get(("R0", D), [])) >= min_jobs and len(cells.get(("R1", D), [])) >= min_jobs})
    idx = {a: [i for i, m in enumerate(meta) if m["arm"] == a] for a in ("R0", "R1", "R2", "R3")}
    eps = 1e-12
    res = {"n_jobs": {a: len(v) for a, v in idx.items()}, "dims": dims, "target": list(S)}
    for w, P in d["P"].items():
        P = P.float()
        def stats(cols):
            v = P[:, cols].sum(-1)                                    # per-job summed mass
            mean = {a: v[ix].mean().item() for a, ix in idx.items()}
            logs = [torch.log(v[cells[("R0", D)]].mean() + eps) - torch.log(v[cells[("R1", D)]].mean() + eps) for D in dims]
            per_dim = {D: round(float(torch.exp(l)), 2) for D, l in zip(dims, logs)}
            # paired per item: R0 vs R1 of the same item and order
            key = {}
            for i, m in enumerate(meta):
                if m["arm"] in ("R0", "R1"):
                    key.setdefault((m["item_id"], m["order"]), {})[m["arm"]] = v[i].item()
            pairs = [x for x in key.values() if len(x) == 2]
            return {"R0_pct": 100 * mean["R0"], "matched_R0_R1": float(torch.exp(torch.stack(logs).mean())),
                    "raw_R0_R1": mean["R0"] / (mean["R1"] + eps), "R0_R2": mean["R0"] / (mean["R2"] + eps),
                    "R0_R3": mean["R0"] / (mean["R3"] + eps), "paired_R0_gt_R1": sum(x["R0"] > x["R1"] for x in pairs) / len(pairs),
                    "dims_R0_gt_R1": sum(v_ > 1 for v_ in per_dim.values()), "per_dim": per_dim}
        o = {"set": stats(list(S.values()))}
        o["pass"] = bool(o["set"]["matched_R0_R1"] >= 3 and o["set"]["R0_R2"] >= 3 and o["set"]["R0_R3"] >= 3)
        o["tokens"] = {k: stats([t]) for k, t in {**S, **X}.items()}
        for k in o["tokens"]:
            o["tokens"][k].pop("per_dim")
        res[w] = o
    res["verdict"] = "PASS" if res[PRIMARY]["pass"] else "FAIL"
    json.dump(res, open(OUT / "confirm_spare.json", "w"), indent=1, ensure_ascii=False)
    out_vol.commit()
    return res


@app.local_entrypoint()
def main(stage: str, set_name: str = "pilot", arms: str = "B1", wording: str = "primary", n_samples: int = 5,
         counterbalance: bool = False):
    if stage == "select":
        print(json.dumps(select.remote(), indent=1, ensure_ascii=False))
        return
    if stage == "confirm":
        print(json.dumps(confirm.remote(), indent=1, ensure_ascii=False))
        return
    if stage == "topicmatch":
        print(json.dumps(topicmatch.remote(), indent=1, ensure_ascii=False))
        return
    if stage == "topicmatch32":
        print(json.dumps(topicmatch.remote("Qwen3-32B", "a2/vocab_scan_a2.pt", "a2/items_a2.jsonl", "Qwen/Qwen3-32B"),
                         indent=1, ensure_ascii=False))
        return
    e = Exp()
    if stage == "tokens":
        print(json.dumps(e.tokens.remote(), ensure_ascii=False)[:2000])
    elif stage == "stability":
        print(e.stability.remote())
    elif stage == "scan":
        print(e.scan.remote())
    elif stage == "scan_spare":
        print(e.scan.remote(32, ("spare",), "scan_spare.pt"))
    elif stage == "readouts":
        print(e.readouts.remote())
    elif stage == "arms":
        print(json.dumps(e.arms.remote(set_name, arms.split(","), wording, n_samples, counterbalance), indent=1))
