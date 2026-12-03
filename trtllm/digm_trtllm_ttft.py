# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Serving cost inside TensorRT-LLM: full KV vs DIGM (end-of-prefill eviction), same model, same prompts.

Measures what the compression manager adds to and saves from a real engine run:
  TTFT        generate(max_tokens=1) wall time, one request at a time. The engine emits the first token
              before update_resources() runs the compression hook, so this is client-visible TTFT and does
              not contain DIGM's work; that is reported separately as
  hook        time inside DIGM's on_context_step_end (scoring + compaction + resize), synchronised, per
              single-request call; it delays the request's second token once
  decode      tokens/s after the first token, one request (smaller KV after compaction)
  batch e2e   output tokens/s for a batch of requests, prefill included (end-to-end serving throughput)
  kv kept     retained prompt tokens per request after the context step

DIGM here is the in-engine prototype (one scoring layer, keys read from the cache, shared keep set,
compaction with the framework's kernel). Prompts are random token ids (content does not matter for cost);
each repetition uses a fresh prompt. Timings are medians after a warm-up and include the LLM API's Python
overhead, which is identical for both configurations.

  DIGM_MODEL=Qwen/Qwen3-1.7B DIGM_MAX_SEQ=33024 DIGM_MEM_FRAC=0.8 python3 digm_trtllm_ttft.py \
      --lengths 4096,8192,16384,32768 --frac 0.25
"""
import argparse
import gc
import importlib.util
import json
import os
import random
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("proto", os.path.join(HERE, "digm_trtllm_proto.py"))
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

import torch  # noqa: E402


def prompts_for(vocab, P, n, rng):
    return [[rng.randrange(1000, vocab - 1000) for _ in range(P)] for _ in range(n)]


def measure(llm, SP, P, a, vocab, rng):
    one = SP(max_tokens=1, temperature=0.0, ignore_eos=True)
    many = SP(max_tokens=a.new, temperature=0.0, ignore_eos=True)
    llm.generate(prompts_for(vocab, P, 1, rng), one, use_tqdm=False)              # warm-up
    proto.EVICT_LOG.clear()
    proto.HOOK_MS.clear()
    ttft, dec = [], []
    for _ in range(a.reps):
        p = prompts_for(vocab, P, 1, rng)
        t = time.perf_counter(); llm.generate(p, one, use_tqdm=False); t1 = time.perf_counter() - t
        p = prompts_for(vocab, P, 1, rng)
        t = time.perf_counter(); llm.generate(p, many, use_tqdm=False); tn = time.perf_counter() - t
        ttft.append(t1 * 1e3)
        dec.append((a.new - 1) / max(tn - t1, 1e-6))
    kept = [e[2] for e in proto.EVICT_LOG if not e[4]]
    hook = [ms for ms, n in proto.HOOK_MS if n == 1]
    r = dict(ttft_ms=statistics.median(ttft), ttft_min_ms=min(ttft), decode_tok_s=statistics.median(dec),
             kv_kept=statistics.median(kept) if kept else P,
             hook_ms=statistics.median(hook) if hook else 0.0, hook_calls=len(hook))
    if P <= a.batch_max_len and a.batch > 1:
        p = prompts_for(vocab, P, a.batch, rng)
        llm.generate(p, many, use_tqdm=False)                                        # warm-up at this batch
        t = time.perf_counter(); outs = llm.generate(prompts_for(vocab, P, a.batch, rng), many, use_tqdm=False)
        secs = time.perf_counter() - t
        r["batch_e2e_tok_s"] = sum(len(o.outputs[0].token_ids) for o in outs) / secs
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--frac", type=float, default=0.25, help="DIGM keeps this fraction of the prompt")
    ap.add_argument("--new", type=int, default=128, help="generated tokens for the decode / batch runs")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--batch-max-len", type=int, default=16384, help="skip the batch run above this length")
    ap.add_argument("--configs", default="full,digm", help="which configurations to run, in this order")
    a = ap.parse_args()
    from tensorrt_llm import SamplingParams
    from transformers import AutoTokenizer
    vocab = AutoTokenizer.from_pretrained(proto.MODEL).vocab_size
    lengths = [int(x) for x in a.lengths.split(",")]
    if max(lengths) + a.new > proto.MAX_SEQ:
        raise SystemExit(f"set DIGM_MAX_SEQ >= {max(lengths) + a.new} (now {proto.MAX_SEQ})")
    proto.install_digm()
    print(f"[ttft] {proto.MODEL}, GPU {torch.cuda.get_device_name()}, DIGM keeps {a.frac:.0%}, "
          f"{a.reps} reps, {a.new} new tokens, batch {a.batch}", flush=True)
    rows = []
    for P in lengths:
        row = dict(P=P)
        cfgs = {"full": None, "digm": max(int(P * a.frac) // 32 * 32, 64)}
        for name in a.configs.split(","):
            budget = cfgs[name]
            rng = random.Random(P)                     # same prompt stream for both configs
            free, total = torch.cuda.mem_get_info()
            print(f"[ttft] P={P:6d} {name:5s} GPU memory free before engine start: {free / 2**30:.2f} of "
                  f"{total / 2**30:.2f} GiB", flush=True)
            llm = proto.make_llm(budget=budget, max_batch_size=max(a.batch, 1))
            try:
                row[name] = measure(llm, SamplingParams, P, a, vocab, rng)
            finally:
                llm.shutdown(); del llm; gc.collect(); torch.cuda.empty_cache()
            m = row[name]
            print(f"[ttft] P={P:6d} {name:5s} TTFT {m['ttft_ms']:8.1f} ms  hook {m['hook_ms']:6.2f} ms  decode {m['decode_tok_s']:7.1f} tok/s  "
                  f"kv kept {m['kv_kept']}" + (f"  batch e2e {m['batch_e2e_tok_s']:.1f} tok/s" if 'batch_e2e_tok_s' in m else ""),
                  flush=True)
        rows.append(row)
    print(f"\n=== TensorRT-LLM serving cost, {proto.MODEL}, DIGM keeps {a.frac:.0%} ===")
    print(f"{'prompt':>7s}{'TTFT full':>11s}{'TTFT DIGM':>11s}{'DIGM hook':>11s}{'% of TTFT':>10s}{'decode full':>13s}"
          f"{'decode DIGM':>13s}{'batch full':>12s}{'batch DIGM':>12s}{'KV kept':>9s}")
    for r in rows:
        if "full" not in r or "digm" not in r:
            continue
        f, d = r["full"], r["digm"]
        bf, bd = f.get("batch_e2e_tok_s"), d.get("batch_e2e_tok_s")
        print(f"{r['P']:>7d}{f['ttft_ms']:>8.1f} ms{d['ttft_ms']:>8.1f} ms{d['hook_ms']:>8.2f} ms"
              f"{100 * d['hook_ms'] / f['ttft_ms']:>9.2f}%"
              f"{f['decode_tok_s']:>9.1f} t/s{d['decode_tok_s']:>9.1f} t/s"
              + (f"{bf:>8.1f} t/s{bd:>8.1f} t/s" if bf and bd else f"{'-':>12s}{'-':>12s}")
              + f"{int(d['kv_kept']):>9d}")
    print("(DIGM hook = scoring + compaction + resize, run after the first token is sent; it delays the second "
          "token once. decode/batch = after compaction, hook cost included)")
    with open(f"ttft_{proto.MODEL.split('/')[-1]}.json", "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
