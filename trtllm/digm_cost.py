# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Cost of scoring + compaction: prefill time, decode speed and peak memory, full KV vs DIGM-Q, DIGM, SnapKV, ChunkKV.

HF transformers + kvpress, batch size 1, question inside the compressed prompt. This measures the *relative*
overhead each method adds to prefill and what the smaller cache buys during decode. It is not a TRT-LLM serving
benchmark (TTFT / throughput under concurrency come from the engine later).

  python digm_cost.py --model Qwen/Qwen3-1.7B
  python digm_cost.py --model Qwen/Qwen3-1.7B --lengths 2000,4000,8000 --keep 0.25 --repeats 5
"""
import argparse
import os
import statistics
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import digm_tasks  # noqa: E402
from digm_ablate_q import DIGMQPress  # noqa: E402
from digm_kvpress_compare import DIGMPress, _add_cache_position, _attn_modules, make_press  # noqa: E402


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@torch.no_grad()
def run_once(model, ids, press, n_decode):
    dev = model.device
    cache = DynamicCache()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t0 = time.perf_counter()
    if press is None:
        out = model(input_ids=ids, past_key_values=cache, logits_to_keep=1)
    else:
        hooks = [m.register_forward_pre_hook(_add_cache_position, with_kwargs=True, prepend=True)
                 for m in _attn_modules(model)]
        try:
            with press(model):
                out = model(input_ids=ids, past_key_values=cache, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
    _sync(dev)
    t1 = time.perf_counter()
    kept = cache.get_seq_length()
    L = ids.shape[1]
    tok = out.logits[0, -1].argmax().view(1, 1)
    for i in range(n_decode):
        out = model(input_ids=tok, past_key_values=cache, position_ids=torch.tensor([[L + i]], device=dev))
        tok = out.logits[0, -1].argmax().view(1, 1)
    _sync(dev)
    t2 = time.perf_counter()
    peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
    return (t1 - t0) * 1000, n_decode / (t2 - t1), kept, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--lengths", default="2000,4000,8000")
    ap.add_argument("--keep", type=float, default=0.25)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--decode", type=int, default=64, help="tokens generated after prefill")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reverse", action="store_true", help="reverse the method order inside each round")
    a = ap.parse_args()

    dev = torch.device(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                                                 attn_implementation="sdpa").to(dev).eval()
    nl = model.config.num_hidden_layers
    cr = round(1 - a.keep, 4)
    methods = [
        ("full KV", None),
        ("DIGM-Q (1 layer, query-aware)", DIGMQPress(compression_ratio=cr, score_layer=nl // 2, mix="query", chunk=8)),
        ("DIGM (key norm)", DIGMPress(compression_ratio=cr, score_layer=nl // 4, chunk=8, recent_frac=0.25)),
        ("SnapKV (all layers)", make_press("snapkv", cr)),
        ("ChunkKV (all layers)", make_press("chunkkv", cr)),
    ]
    if a.reverse:
        methods = [methods[0]] + methods[1:][::-1]   # full KV stays first: it is the reference for the overhead
    lengths = [int(x) for x in a.lengths.split(",")]
    print(f"[cost] {a.model} ({nl} layers), keep {a.keep}, batch 1, question in prefill, "
          f"{a.repeats} interleaved rounds (median), {a.decode} decode tokens, {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}",
          flush=True)
    rows = []
    for L in lengths:
        c = digm_tasks.make_cases(tok, "mk", [L], [0.5], seed=7)[0]
        ids = tok(c["prompt"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        for _, press in methods:                          # warm-up every method once
            run_once(model, ids, press, 4)
        res = {name: ([], [], 0, 0.0) for name, _ in methods}
        for _ in range(a.repeats):                        # interleaved: each round times every method once,
            for name, press in methods:                   # so slow drift (heat, clocks) hits all methods equally
                p, d, kept, pk = run_once(model, ids, press, a.decode)
                pre, dec, _, peak = res[name]
                pre.append(p)
                dec.append(d)
                res[name] = (pre, dec, kept, max(peak, pk))
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        base = statistics.median(res["full KV"][0])
        for name, _ in methods:
            pre, dec, kept, peak = res[name]
            p_med, d_med = statistics.median(pre), statistics.median(dec)
            rows.append((ids.shape[1], name, p_med, p_med - base, d_med, kept, peak))
            print(f"[cost] len {ids.shape[1]:>5d}  {name:30s} prefill {p_med:8.1f} ms  (+{p_med - base:7.1f} ms vs full)  "
                  f"decode {d_med:6.1f} tok/s  KV kept {kept:>5d}  peak {peak:7.0f} MiB", flush=True)
    print(f"\n=== scoring + compaction cost, {a.model}, keep {a.keep} (median of {a.repeats}) ===")
    print(f"{'tokens':>7s}  {'method':30s}{'prefill ms':>11s}{'overhead ms':>13s}{'decode tok/s':>14s}{'KV kept':>9s}{'peak MiB':>10s}")
    for r in rows:
        print(f"{r[0]:>7d}  {r[1]:30s}{r[2]:>11.1f}{r[3]:>+13.1f}{r[4]:>14.1f}{r[5]:>9d}{r[6]:>10.0f}")
    print("\noverhead = prefill time with the method minus full-KV prefill (scoring + selection + compaction).")


if __name__ == "__main__":
    main()
