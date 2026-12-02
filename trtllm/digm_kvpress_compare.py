# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""DIGM vs published KV-compression baselines in kvpress (HF transformers), on the same prompts as the TRT-LLM bench.

kvpress setting (its standard benchmark protocol): the CONTEXT is compressed at prefill, the QUESTION is appended
afterwards uncompressed, then greedy decoding with original RoPE positions. So every press is question-agnostic.
(The TRT-LLM prototype compresses context + question together; numbers are comparable in trend, not 1:1.)

Needs: torch, transformers, kvpress, a CUDA GPU; digm_tasks.py in the same folder.
  python3 digm_kvpress_compare.py --quick
  python3 digm_kvpress_compare.py --task mk 2>&1 | tee kvpress_mk.log
"""
import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import digm_tasks  # noqa: E402
import kvpress  # noqa: E402
from kvpress import ScorerPress  # noqa: E402


@dataclass
class DIGMPress(ScorerPress):
    """Our kvpress DIGM press: z-scored mean key norm, keep LOW norms, max-pool 5, pin 4 sinks + the most recent
    recent_frac of the kept budget. Layer 0 scores itself; layers >= 1 share the layer-1 scores
    (the TRT-LLM prototype uses the layer-1 scores for every layer, including layer 0)."""
    compression_ratio: float = 0.0
    score_layer: int = 1
    n_sink: int = 4
    recent_frac: float = 0.5
    pool: int = 5
    chunk: int = 1

    def _sc(self, keys):
        n = keys.float().norm(dim=-1).mean(dim=1, keepdim=True)                  # [b, 1, L]
        n = (n - n.mean(-1, keepdim=True)) / (n.std(-1, keepdim=True) + 1e-6)
        b, h, L = n.shape
        s = F.max_pool1d((-n).reshape(b * h, 1, L), self.pool, 1, self.pool // 2).reshape(b, h, L)
        if self.chunk > 1:                                                      # whole-chunk decisions
            pad = (-L) % self.chunk
            c = F.pad(s, (0, pad), value=0.0).reshape(b, h, -1, self.chunk).mean(-1)
            s = c.repeat_interleave(self.chunk, dim=-1)[..., :L]
        return s

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        layer = getattr(module, "layer_idx", 0)
        if layer <= self.score_layer or getattr(self, "_shared", None) is None:
            s = self._sc(keys)
            if layer == self.score_layer:
                self._shared = s
        else:
            s = self._shared
        s = s.clone()
        seq = s.shape[-1]
        n_keep = max(int(seq * (1 - self.compression_ratio)), 1)
        s[..., : self.n_sink] = float("inf")
        s[..., -max(int(n_keep * self.recent_frac), 1):] = float("inf")
        return s.expand(-1, keys.shape[1], -1)


DIGMV = dict(score_layer=1, chunk=1, recent_frac=0.5)   # set from --digm-* flags
DIGMQ = dict(score_layer=14, mix="query", chunk=8, recent_frac=0.25)   # set from --digmq-* flags


def make_press(name, cr):
    if name == "full":
        return None
    if name == "digm":
        return DIGMPress(compression_ratio=cr)
    if name == "digmv":
        return DIGMPress(compression_ratio=cr, **DIGMV)
    if name == "digmq":   # single-layer, question-aware, chunked (see digm_ablate_q.py)
        from digm_ablate_q import DIGMQPress
        return DIGMQPress(compression_ratio=cr, **DIGMQ)
    if name == "chunkkv":
        if not hasattr(kvpress, "ChunkKVPress"):
            return "missing"
        return kvpress.ChunkKVPress(press=kvpress.SnapKVPress(compression_ratio=cr), chunk_length=20)
    cls = {"streaming": "StreamingLLMPress", "snapkv": "SnapKVPress", "knorm": "KnormPress",
           "expected_attention": "ExpectedAttentionPress", "keydiff": "KeyDiffPress", "tova": "TOVAPress"}[name]
    if not hasattr(kvpress, cls):
        return "missing"
    return getattr(kvpress, cls)(compression_ratio=cr)


def _add_cache_position(module, args, kwargs):
    """transformers >= ~5.1x no longer passes `cache_position` to attention layers, but kvpress <= 0.5.x hooks read
    kwargs["cache_position"] to detect prefill. During our prefill pass the cache starts empty, so it is arange(q_len)."""
    if kwargs.get("cache_position") is None:
        hs = kwargs.get("hidden_states", args[0] if args else None)
        kwargs = dict(kwargs)
        kwargs["cache_position"] = torch.arange(hs.shape[1], device=hs.device)
        return args, kwargs
    return None


def _attn_modules(model):
    return [layer.self_attn for layer in model.model.layers]


@torch.no_grad()
def answer(model, tok, case, press, max_new_tokens=16, question_in_prefill=None):
    """Greedy answer with the press applied at prefill.
    question_in_prefill=False (kvpress protocol): compress the context, then append the question uncompressed.
    question_in_prefill=True (TRT-LLM use case): compress context + question together, then decode."""
    qin = QIN if question_in_prefill is None else question_in_prefill
    dev = model.device
    text = case["prompt"] if qin else case["context"]
    ctx = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    cache = DynamicCache()

    def prefill():
        if qin:
            return model(input_ids=ctx, past_key_values=cache, logits_to_keep=1)
        model.model(input_ids=ctx, past_key_values=cache)
        return None

    if press is None:
        out = prefill()
    else:
        # prepend=True so the cache_position fix runs before kvpress's own pre-hooks (if any)
        hooks = [m.register_forward_pre_hook(_add_cache_position, with_kwargs=True, prepend=True)
                 for m in _attn_modules(model)]
        try:
            with press(model):
                out = prefill()
        finally:
            for h in hooks:
                h.remove()
    kept = cache.get_seq_length()
    L = ctx.shape[1]
    if qin:
        pos = torch.tensor([[L]], device=dev)
    else:
        q = tok(case["question"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        qpos = torch.arange(L, L + q.shape[1], device=dev).unsqueeze(0)
        out = model(input_ids=q, past_key_values=cache, position_ids=qpos)
        pos = qpos[:, -1:] + 1
    ids = [out.logits[0, -1].argmax()]
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for i in range(max_new_tokens - 1):
        if int(ids[-1]) in eos:
            break
        out = model(input_ids=ids[-1].view(1, 1), past_key_values=cache, position_ids=pos + i)
        ids.append(out.logits[0, -1].argmax())
    return tok.decode(torch.stack(ids), skip_special_tokens=True), kept, L


QIN = False  # set by --question-in-prefill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--task", default="mk", choices=list(digm_tasks.TASKS))
    ap.add_argument("--lengths", default="2000,4000,7000")
    ap.add_argument("--depths", type=int, default=10)
    ap.add_argument("--keeps", default="0.25,0.5")
    ap.add_argument("--presses", default="full,digm,streaming,snapkv,knorm,expected_attention,keydiff")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--question-in-prefill", action="store_true",
                    help="compress context + question together (the TRT-LLM use case); default appends the question after")
    ap.add_argument("--digm-layer", type=int, default=1, help="'digmv' press: score layer")
    ap.add_argument("--digm-chunk", type=int, default=1, help="'digmv' press: chunk size")
    ap.add_argument("--digm-recent", type=float, default=0.5, help="'digmv' press: recent share of the budget")
    ap.add_argument("--digmq-layer", type=int, default=14, help="'digmq' press: score layer")
    ap.add_argument("--digmq-chunk", type=int, default=8, help="'digmq' press: chunk size")
    ap.add_argument("--digmq-mix", default="query", choices=["norm", "query", "both"])
    a = ap.parse_args()
    DIGMQ.update(score_layer=a.digmq_layer, chunk=a.digmq_chunk, mix=a.digmq_mix)
    DIGMV.update(score_layer=a.digm_layer, chunk=a.digm_chunk, recent_frac=a.digm_recent)
    global QIN
    QIN = a.question_in_prefill
    lengths = [int(x) for x in a.lengths.split(",")]
    keeps = [float(x) for x in a.keeps.split(",")]
    depths = digm_tasks.depth_grid(a.depths)
    if a.quick:
        lengths, depths, keeps = [2000], [0.1, 0.5, 0.9], [0.25]

    tok = AutoTokenizer.from_pretrained(a.model)
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = {"dtype": torch.bfloat16} if (major, minor) >= (4, 56) else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="sdpa", device_map="cuda:0",
                                                 **dtype_kw).eval()
    cases = digm_tasks.make_cases(tok, a.task, lengths, depths, seed=a.seed)
    print(f"[kvpress] model {a.model}, task {a.task}, seed {a.seed}, {len(cases)} prompts; digmv = {DIGMV}; digmq = {DIGMQ}; "
          f"question {'IN prefill (compressed with context)' if QIN else 'appended after compression'}",
          flush=True)
    rows, presses = [], [p for p in a.presses.split(",") if p]
    for name in presses:
        for keep in ([1.0] if name == "full" else keeps):
            press = make_press(name, round(1 - keep, 4))
            if press == "missing":
                print(f"[kvpress] {name}: not in this kvpress version, skipped", flush=True)
                break
            for L in lengths:
                group = [c for c in cases if c["length"] == L]
                t, hits = time.time(), 0
                for c in group:
                    try:
                        text, kept, ctx_len = answer(model, tok, c, press)
                    except Exception as e:  # keep the sweep going; report the failure
                        text, kept, ctx_len = f"ERROR {type(e).__name__}: {e}"[:60], -1, -1
                    ok = int(c["answer"] in text)
                    hits += ok
                    rows.append(dict(task=a.task, model=a.model, press=name, keep=keep, length=L, ctx=ctx_len,
                                     kept=kept, depth=c["depth"], answer=c["answer"], found=ok,
                                     output=text.strip().replace("\n", " ")[:48]))
                print(f"[kvpress] {name:18s} keep={keep:<5} len~{L}: {hits}/{len(group)} ({time.time() - t:.1f}s)",
                      flush=True)
            torch.cuda.empty_cache()

    tag = f"{a.task}_{a.model.split('/')[-1]}" + ("_qin" if QIN else "") + ("_quick" if a.quick else "")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"kvpress_{tag}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n=== kvpress {a.task} accuracy, {a.model}, question {'in prefill' if QIN else 'after'} (found / prompts) ===")
    print(f"{'press':20s}{'keep':>6s}" + "".join(f"{f'len~{L}':>11s}" for L in lengths) + f"{'total':>10s}")
    for name in presses:
        for keep in ([1.0] if name == "full" else keeps):
            sel = [x for x in rows if x["press"] == name and x["keep"] == keep]
            if not sel:
                continue
            cells = [f"{sum(x['found'] for x in sel if x['length'] == L)}/{sum(1 for x in sel if x['length'] == L)}"
                     for L in lengths]
            print(f"{name:20s}{keep:>6.2f}" + "".join(f"{c:>11s}" for c in cells)
                  + f"{sum(x['found'] for x in sel)}/{len(sel)}".rjust(10))
    bad = [x for x in rows if str(x["output"]).startswith("ERROR")]
    if bad:
        print(f"\n[kvpress] {len(bad)} prompts errored, e.g. {bad[0]['press']}: {bad[0]['output']}")
    print(f"\n[kvpress] wrote {out}")


if __name__ == "__main__":
    main()
