"""
RCA rerun on benchmark v2: QLoRA training and report generation (GPU stage).

    python scripts/rca_v2_run.py --smoke                      # a few minutes: real 4-bit path + time forecast
    python scripts/rca_v2_run.py                              # Qwen2.5-7B, 3 seeds, 5 conditions; resumable
    python scripts/rca_v2_run.py --model 3B --conditions hints full

2 x 2 design. All conditions share one prompt, the same windows and the same training budget; they
differ only in what the language model receives in addition to the raw telemetry text:

                      no detector text        detector text (alarm, suspect buses, top-K)
    no graph tokens   text                    hints
    graph tokens      tokens                  full   (= EdgePhyGraph-SLM)

plus zero_shot (the untrained model with the "text" prompt) and full_shuffled (the trained "full"
model, but each window gets the graph tokens of another window; costs no extra training).

Reads experiments/rca_v2/packs, writes one JSON per job to --out and skips finished jobs, so an
interrupted run continues where it stopped. No simulator is needed here.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from cell_loader import REPO_ROOT, load_defs

MODELS = {                          # pinned revisions; 0.5B is for tests only
    "0.5B": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "3B": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "7B": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}
CONDITIONS = {                      # graph tokens, detector text, trained
    "zero_shot": (False, False, False),
    "text": (False, False, True),
    "hints": (False, True, True),
    "tokens": (True, False, True),
    "full": (True, True, True),
}
# Most informative jobs first, so that an early stop still leaves complete comparisons.
ORDER = ["full", "hints", "text", "tokens", "zero_shot"]
HP = {"epochs": 2, "batch_size": 2, "grad_accum": 4, "lr": 2.0e-4, "proj_lr": 5.0e-4, "lora_r": 16, "lora_alpha": 32,
      "lora_dropout": 0.05, "entity_token_weight": 2.0, "align_epochs": 15, "align_lr": 2e-3, "max_grad_norm": 1.0,
      "max_new_tokens": 288}      # v2 reference reports reach about 250 tokens; the published 180 would cut most attacks
PACKS = os.path.join(REPO_ROOT, "experiments", "rca_v2", "packs")
OUT = os.path.join(REPO_ROOT, "experiments", "rca_v2", "runs")


def load_pack(path):
    """-> (head, rows, arrays). Same format as rca_v2_pack.load_pack, without importing the simulator."""
    with np.load(path, allow_pickle=False) as d:
        m = json.loads(d["meta"].tobytes().decode())
        return m["head"], m["rows"], {k: d[k] for k in d.files if k != "meta"}


def build_prompt(row, head, system, tokens, hints):
    """(text before the graph tokens, text after them). Identical in all conditions except the two marked parts."""
    pre = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
           f"Raw Telemetry Observation:\n{row['telemetry']}\n")
    if hints:
        status = "ALERT" if row["prob"] > head["t_graph"] else "NORMAL"
        pre += (f"PH-STGNN Screening: Status={status} (p={row['prob']:.3f}, thr={head['t_graph']:.2f}), "
                f"Suspect Buses={row['suspects']}, Top-K={row['topk']}.\n")
    if tokens:
        pre += "Localized Subgraph Anomaly Tokens: "
    suf = ("\n" if tokens else "") + (
        "Produce the schema-constrained Root-Cause Analysis (RCA) report starting with [ALERT: STEALTHY AC-FDIA] "
        "or [NORMAL: ...].<|im_end|>\n<|im_start|>assistant\n")
    return pre, suf


def shuffled_partner(n, seed):
    """A fixed-point-free permutation: window i is shown the graph tokens of window perm[i]."""
    order = np.random.default_rng([seed, n]).permutation(n)
    perm = np.empty(n, dtype=int)
    perm[order] = np.roll(order, 1)
    return perm


class Runner:
    """One job: load a fresh base model, train one condition, generate the reports."""

    def __init__(self, a, pack_path):
        import torch
        self.a, self.torch = a, torch
        self.cuda = torch.cuda.is_available()
        self.dev = torch.device("cuda" if self.cuda else "cpu")
        self.dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if self.cuda else torch.float32
        self.head, self.rows, self.arr = load_pack(pack_path)
        self.idx = {s: [i for i, r in enumerate(self.rows) if r["split"] == s] for s in ("slm", "test", "zeroday")}
        self.d = load_defs(("compute_entity_token_weights", "compute_masked_lm_weighted_loss", "supcon_graph_text_loss",
                            "CrossModalProjector", "PowerSampler", "sample_gpu_power_w", "SLM_SYSTEM_PROMPT", "ENTITY_TOKEN_RE"),
                           self.dev)

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def load_base(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        torch, a = self.torch, self.a
        self.tok = AutoTokenizer.from_pretrained(a.model_id, revision=a.revision)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"dtype": self.dtype}
        if not a.no_quant:
            kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                             bnb_4bit_compute_dtype=self.dtype, bnb_4bit_use_double_quant=True),
                      device_map={"": 0} if self.cuda else "cpu")
        m = AutoModelForCausalLM.from_pretrained(a.model_id, revision=a.revision, **kw)
        self.model_commit = getattr(m.config, "_commit_hash", None)
        return m if not a.no_quant else m.to(self.dev)

    def embed(self, text):
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.dev)
        return self.emb(ids)[0].to(self.dtype), ids[0]

    def graph_tokens(self, rows_idx):
        t = self.torch
        z = t.tensor(self.arr["z_sub"][rows_idx], device=self.dev)
        k = t.tensor(self.arr["topk_idx"][rows_idx].astype(np.int64), device=self.dev)
        return self.projector(z, k)

    def prompt_embeds(self, i, use_tokens, use_hints, ztok=None):
        pre, suf = build_prompt(self.rows[i], self.head, self.d.SLM_SYSTEM_PROMPT, use_tokens, use_hints)
        parts = [self.embed(pre)[0]] + ([ztok.to(self.dtype)] if use_tokens else []) + [self.embed(suf)[0]]
        return self.torch.cat(parts)

    # ---- training -------------------------------------------------------------------------------
    def align_projector(self, train_idx):
        """Stage 1B of the paper: InfoNCE alignment of the projector to frozen summary embeddings."""
        torch, hp = self.torch, self.a.hp
        table = self.emb.weight.detach().float()
        opt = torch.optim.AdamW(self.projector.parameters(), lr=hp["align_lr"])
        losses = []
        for _ in range(hp["align_epochs"]):
            for st in range(0, len(train_idx) - 1, 32):
                ch = train_idx[st: st + 32]
                sums = [self.rows[i]["summary_text"] for i in ch]
                tk = self.tok(sums, padding=True, truncation=True, max_length=96, return_tensors="pt").to(self.dev)
                w = tk["attention_mask"].unsqueeze(-1).float()
                v = (torch.nn.functional.embedding(tk["input_ids"], table) * w).sum(1) / w.sum(1).clamp(min=1.0)
                loss = self.d.supcon_graph_text_loss(self.graph_tokens(ch).mean(1), v, labels_list=sums)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
        return losses

    def train(self, base, use_tokens, use_hints, train_idx):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import get_cosine_schedule_with_warmup
        torch, hp = self.torch, self.a.hp
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                               gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none",
                                                task_type="CAUSAL_LM"))
        self.emb = model.get_input_embeddings()
        lora = [p for p in model.parameters() if p.requires_grad]
        groups, params, log = [{"params": lora, "lr": hp["lr"]}], list(lora), {}
        if use_tokens:
            std = float(self.emb.weight.detach().float().std())
            self.projector = self.d.CrossModalProjector(self.head["n_buses"], self.arr["z_sub"].shape[-1],
                                                        base.config.hidden_size, target_emb_std=std).to(self.dev)
            log["align_loss"] = self.align_projector(train_idx)
            groups.insert(0, {"params": list(self.projector.parameters()), "lr": hp["proj_lr"]})
            params += list(self.projector.parameters())
        if self.cuda:
            import bitsandbytes as bnb
            opt = bnb.optim.PagedAdamW8bit(groups, weight_decay=0.01)
        else:
            opt = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = hp["epochs"] * math.ceil(len(train_idx) / (hp["batch_size"] * hp["grad_accum"]))
        sched = get_cosine_schedule_with_warmup(opt, max(2, steps // 10), steps)
        model.train()
        log["loss"], t0, n = [], time.perf_counter(), 0
        for ep in range(hp["epochs"]):
            order = list(train_idx)
            random.Random(self.head["seed"] * 100 + ep).shuffle(order)
            chunks = [order[s: s + hp["batch_size"]] for s in range(0, len(order), hp["batch_size"])]
            for c, chunk in enumerate(chunks):
                z = self.graph_tokens(chunk) if use_tokens else [None] * len(chunk)
                seqs = []
                for i, zi in zip(chunk, z):
                    p = self.prompt_embeds(i, use_tokens, use_hints, zi)
                    e, ids = self.embed(self.rows[i]["rca_text"] + "<|im_end|>")
                    assert len(ids) <= hp["max_new_tokens"], f"reference has {len(ids)} tokens"
                    seqs.append((torch.cat([p, e]), len(p), ids))
                L, D = max(len(s[0]) for s in seqs), seqs[0][0].size(1)
                pe = torch.zeros(len(seqs), L, D, dtype=self.dtype, device=self.dev)
                pm = torch.zeros(len(seqs), L, dtype=torch.long, device=self.dev)
                pl, pw = torch.full_like(pm, -100), torch.zeros(len(seqs), L, device=self.dev)
                for b, (e, n_p, ids) in enumerate(seqs):
                    pe[b, : len(e)], pm[b, : len(e)], pl[b, n_p: len(e)] = e, 1, ids
                    pw[b, n_p: len(e)] = self.d.compute_entity_token_weights(ids, self.tok, hp["entity_token_weight"])
                with torch.amp.autocast(self.dev.type, dtype=self.dtype, enabled=self.cuda):
                    loss = self.d.compute_masked_lm_weighted_loss(model, pe, pm, pl, pw)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"loss is {float(loss)} at epoch {ep}, batch {c}")
                (loss / hp["grad_accum"]).backward()
                log["loss"].append(float(loss.detach()))
                n += 1
                if (c + 1) % hp["grad_accum"] == 0 or c + 1 == len(chunks):
                    torch.nn.utils.clip_grad_norm_(params, hp["max_grad_norm"])
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if n % 40 == 0:
                    print(f"    batch {n}/{len(chunks) * hp['epochs']}  loss {np.mean(log['loss'][-40:]):.3f}  "
                          f"{(time.perf_counter() - t0) / n:.2f} s/batch", flush=True)
        self.sync()
        log.update(train_s=time.perf_counter() - t0, microbatches=n, optimizer_steps=steps)
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        return model, log

    # ---- generation -----------------------------------------------------------------------------
    def generate(self, model, batch, max_new_tokens):
        """Greedy decoding of left-padded prompt embeddings; returns token lists cut at the end mark."""
        torch = self.torch
        L = max(len(e) for e in batch)
        pe = torch.zeros(len(batch), L, batch[0].size(1), dtype=self.dtype, device=self.dev)
        pm = torch.zeros(len(batch), L, dtype=torch.long, device=self.dev)
        for b, e in enumerate(batch):
            pe[b, L - len(e):], pm[b, L - len(e):] = e, 1
        ends = sorted({self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")})
        # The repetition penalty is switched off explicitly: Qwen's default (1.05) penalizes bus numbers that must recur.
        with torch.no_grad(), torch.amp.autocast(self.dev.type, dtype=self.dtype, enabled=self.cuda):
            out = model.generate(inputs_embeds=pe, attention_mask=pm, max_new_tokens=max_new_tokens, do_sample=False,
                                 num_beams=1, repetition_penalty=1.0, temperature=None, top_p=None,
                                 top_k=None, use_cache=True, pad_token_id=self.tok.pad_token_id,
                                 eos_token_id=ends)
        self.sync()
        res = []
        for row in out.tolist():
            stop = next((k for k, t in enumerate(row) if t in ends), None)
            res.append((row if stop is None else row[:stop], stop is None))
        return res

    def reports(self, model, use_tokens, use_hints, ids, shuffle):
        torch, out = self.torch, []
        src = dict(zip(ids, np.array(ids)[shuffled_partner(len(ids), self.head["seed"])])) if shuffle else {i: i for i in ids}
        for st in range(0, len(ids), self.a.gen_batch):
            ch = ids[st: st + self.a.gen_batch]
            with torch.no_grad():
                z = self.graph_tokens([int(src[i]) for i in ch]) if use_tokens else [None] * len(ch)
                e = [self.prompt_embeds(i, use_tokens, use_hints, zi) for i, zi in zip(ch, z)]
            for i, (toks, cut) in zip(ch, self.generate(model, e, self.a.hp["max_new_tokens"])):
                out.append({"row": int(i), "gen": self.tok.decode(toks, skip_special_tokens=True).strip(),
                            "new_tokens": len(toks), "truncated": bool(cut)})
        return out

    def latency(self, model, use_tokens, use_hints, ids):
        """
        Single-window cost from telemetry text and frozen detector outputs (projector included, detector not):
        time to first token and full report, after one warm-up window.
        """
        ttft, full, watts, joule, n_tok = [], [], [], [], []
        for k, i in enumerate(ids):
            t0 = time.perf_counter()
            with self.torch.no_grad():
                z = self.graph_tokens([i])[0] if use_tokens else None
                e = self.prompt_embeds(i, use_tokens, use_hints, z)
            self.sync()
            t_in = time.perf_counter() - t0
            self.generate(model, [e], 1)
            t1 = time.perf_counter()
            with self.d.PowerSampler() as p:
                r = self.generate(model, [e], self.a.hp["max_new_tokens"])
            if k:
                ttft.append(1e3 * (t1 - t0))
                full.append(1e3 * (t_in + p.elapsed_s))
                watts.append(p.mean_w)
                joule.append(p.energy_j)
                n_tok.append(len(r[0][0]))
        m = lambda v: float(np.mean(v)) if v else None
        return {"windows": len(full), "ttft_ms": m(ttft), "report_ms": m(full), "power_w": m(watts), "energy_j": m(joule),
                "tokens_per_report": m(n_tok)}

    def run(self, cond):
        torch, a = self.torch, self.a
        use_tokens, use_hints, trained = CONDITIONS[cond]
        for f in (random.seed, np.random.seed, torch.manual_seed):
            f(self.head["seed"])
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        base = self.load_base()
        rec = {"load_s": time.perf_counter() - t0}
        train_idx = balanced(self.rows, self.idx["slm"], a.max_train, self.head["seed"])
        if trained:
            model, rec["training"] = self.train(base, use_tokens, use_hints, train_idx)
            if self.cuda:
                rec["train_peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        else:
            model, self.emb = base, base.get_input_embeddings()
        model.eval()
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ev = {s: balanced(self.rows, self.idx[s], a.max_eval, self.head["seed"]) for s in ("test", "zeroday")}
        rec["latency"] = self.latency(model, use_tokens, use_hints, ev["test"][: a.latency_windows + 1])
        if self.cuda:
            rec["infer_peak_vram_gb_batch1"] = torch.cuda.max_memory_allocated() / 2 ** 30
        t0 = time.perf_counter()
        rec["reports"] = {s: self.reports(model, use_tokens, use_hints, ids, False) for s, ids in ev.items()}
        self.sync()
        rec["generation_s"] = time.perf_counter() - t0
        if cond == "full":
            rec["reports_shuffled_tokens"] = {s: self.reports(model, True, True, ids, True) for s, ids in ev.items()}
        if a.save_adapters and trained:
            p = os.path.join(a.out, "adapters", slug(a, self.head, cond))
            model.save_pretrained(p)
            if use_tokens:
                torch.save(self.projector.state_dict(), os.path.join(p, "projector.pt"))
        rec["model_commit"] = self.model_commit
        return rec


def balanced(rows, ids, limit, seed):
    """All rows, or a scenario-balanced random subset of `limit` rows."""
    if not limit or limit >= len(ids):
        return list(ids)
    rng, by = random.Random(seed), {}
    for i in ids:
        by.setdefault(rows[i]["scenario"], []).append(i)
    for v in by.values():
        rng.shuffle(v)
    names = sorted(by)
    out = [by[s][k] for k in range(max(map(len, by.values()))) for s in names if k < len(by[s])]
    return out[:limit]


def slug(a, head, cond):
    return f"{head['case']}_s{head['seed']}_{a.tag}_{cond}"


def fingerprint(a, pack_path, cond):
    """Everything that defines a job. A result with another fingerprint is never reused or overwritten."""
    with open(pack_path, "rb") as f:
        pack = hashlib.sha256(f.read()).hexdigest()
    return {"model_id": a.model_id if a.model in MODELS else a.tag, "revision": a.revision, "condition": cond, "pack_sha256": pack, "quantized": not a.no_quant,
            "hyperparameters": a.hp, "max_train": a.max_train, "max_eval": a.max_eval, "protocol": 1}


def versions():
    import torch
    from importlib.metadata import PackageNotFoundError, version
    v = {"python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            v[p] = version(p)
        except PackageNotFoundError:
            v[p] = None
    try:
        v["repo_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return v


def finished(path, fp):
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        old = json.load(f)["job"]
    if old != fp:
        raise SystemExit(f"{path} was made with other settings; choose another --out or move it away.\n"
                         + "\n".join(f"  {k}: {old.get(k)} != {fp[k]}" for k in fp if old.get(k) != fp[k]))
    return True


def forecast(a, done, jobs_left):
    """Projects the remaining queue from measured times (forecast, not a guarantee)."""
    train = [r["training"]["train_s"] / r["training"]["microbatches"] for r in done if "training" in r]
    gen = [r["generation_s"] / sum(math.ceil(len(v) / a.gen_batch) for v in r["reports"].values()) for r in done]
    if not train or not gen:
        return None
    mb = 2 * math.ceil(660 / HP["batch_size"])
    passes = lambda c: 2 * math.ceil(110 / a.gen_batch) * (2 if c == "full" else 1)
    load = np.mean([r["load_s"] for r in done])
    return sum(load + (mb * np.mean(train) if CONDITIONS[c][2] else 0) + passes(c) * np.mean(gen) for _, c in jobs_left) / 3600


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="7B", help="7B, 3B, 0.5B or a local model directory (tests)")
    ap.add_argument("--case", default="ieee39")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--conditions", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--packs", default=PACKS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--latency-windows", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0, help="0 = all")
    ap.add_argument("--max-eval", type=int, default=0, help="per split; 0 = all")
    ap.add_argument("--save-adapters", action="store_true")
    ap.add_argument("--no-quant", action="store_true", help="full precision (CPU tests only)")
    ap.add_argument("--smoke", action="store_true", help="tiny run of 'full' and 'text' into <out>/../smoke with a time forecast")
    ap.add_argument("--job", nargs=2, metavar=("SEED", "CONDITION"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.model not in MODELS and not os.path.isdir(a.model):
        ap.error(f"--model must be one of {sorted(MODELS)} or a local directory")
    (a.model_id, a.revision), a.hp = MODELS.get(a.model, (a.model, None)), dict(HP)
    a.tag = a.model if a.model in MODELS else os.path.basename(os.path.normpath(a.model))
    if any(p in os.path.abspath(a.out) for p in ("full_paper", "quick_verify")):
        ap.error("refusing to write into the preserved legacy results")
    if a.smoke:
        a.out = os.path.join(os.path.dirname(os.path.abspath(a.out)), "smoke")
        a.seeds, a.conditions, a.max_train, a.max_eval, a.latency_windows = a.seeds[:1], ["full", "text"], 44, a.gen_batch, 1
        a.hp["epochs"] = 1
    os.makedirs(a.out, exist_ok=True)

    if a.job:                                                   # child process: exactly one job
        seed, cond = int(a.job[0]), a.job[1]
        pack = os.path.join(a.packs, f"{a.case}_s{seed}.npz")
        r = Runner(a, pack)
        rec = {"job": fingerprint(a, pack, cond), "versions": versions(), "gen_batch": a.gen_batch, **r.run(cond)}
        path = os.path.join(a.out, slug(a, r.head, cond) + ".json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        os.replace(path + ".tmp", path)
        return

    jobs = [(s, c) for s in a.seeds for c in ORDER if c in a.conditions]
    name = lambda s, c: os.path.join(a.out, f"{a.case}_s{s}_{a.tag}_{c}.json")
    todo = [(s, c) for s, c in jobs if not finished(name(s, c), fingerprint(a, os.path.join(a.packs, f"{a.case}_s{s}.npz"), c))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already finished -> {a.out}", flush=True)

    def outlook(left):
        done = []
        for j in jobs:
            if os.path.exists(name(*j)):
                with open(name(*j), encoding="utf-8") as f:
                    done.append(json.load(f))
        left = [(q, x) for q in (42, 43, 44) for x in ORDER] if a.smoke else left
        h = forecast(a, done, left)
        return f"forecast for the {'full 15-job queue' if a.smoke else f'{len(left)} jobs left'}: {h:.1f} h" if h and left else ""
    for k, (s, c) in enumerate(todo):
        print(f"[{k + 1}/{len(todo)}] seed {s}, {a.tag}, {c}", flush=True)
        t0 = time.time()
        # One process per job: a crash or leaked GPU memory cannot affect the next job.
        subprocess.run([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--job", str(s), c], check=True)
        with open(name(s, c), encoding="utf-8") as f:
            r = json.load(f)
        print(f"    done in {(time.time() - t0) / 60:.1f} min, inference VRAM {r.get('infer_peak_vram_gb_batch1') or 0:.1f} GB, "
              f"report {r['latency']['report_ms'] / 1e3:.1f} s, truncated "
              f"{sum(x['truncated'] for v in r['reports'].values() for x in v)}. {outlook(todo[k + 1:])}", flush=True)
    if a.smoke:
        print(f"smoke test passed; {outlook([])}")
        return
    print("all requested jobs are finished; next: python scripts/rca_v2_report.py")


if __name__ == "__main__":
    main()
