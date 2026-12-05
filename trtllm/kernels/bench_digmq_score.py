# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Check the fused DIGM-Q scoring kernel against the PyTorch reference on the GPU, then time both.

  python3 bench_digmq_score.py                 # Qwen3-1.7B and Qwen3-8B / Llama-8B shaped heads
  python3 bench_digmq_score.py --lengths 4096,8192,16384,32768
"""
import argparse

import torch

from digmq_score_triton import digmq_scores, reference_scores

SHAPES = {  # name: (query heads, kv heads, head dim)
    "Qwen3-1.7B": (16, 8, 128),
    "Qwen3-8B / Llama-3-8B": (32, 8, 128),
}


def timed(fn, reps=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--keep", type=float, default=0.25)
    a = ap.parse_args()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}  window {a.window}  dtype bf16\n")
    print(f"{'model shape':24s}{'prompt':>8s}{'max rel err':>13s}{'top-k overlap':>15s}{'PyTorch':>11s}{'fused':>10s}{'speed-up':>10s}")
    for name, (Hq, Hkv, D) in SHAPES.items():
        for P in [int(x) for x in a.lengths.split(",")]:
            try:
                q = torch.randn(Hq, a.window, D, device=dev, dtype=dt)
                k = torch.randn(Hkv, P, D, device=dev, dtype=dt)
                ref = reference_scores(q, k)
            except torch.OutOfMemoryError:
                print(f"{name:24s}{P:>8d}   out of memory for the reference, skipped")
                torch.cuda.empty_cache()
                continue
            out = digmq_scores(q, k)
            rel = ((out - ref).abs().max() / ref.abs().max()).item()
            n_keep = int(P * a.keep)
            overlap = len(set(torch.topk(out, n_keep).indices.tolist())
                          & set(torch.topk(ref, n_keep).indices.tolist())) / n_keep
            t_ref = timed(lambda: reference_scores(q, k))
            t_fused = timed(lambda: digmq_scores(q, k))
            print(f"{name:24s}{P:>8d}{rel:>13.1e}{overlap:>15.3f}{t_ref:>9.2f}ms{t_fused:>8.2f}ms{t_ref / t_fused:>9.1f}x")
            del q, k, ref, out
            torch.cuda.empty_cache()
    print("\nmax rel err: fused vs reference, relative to the largest score (bf16 inputs; expect ~1e-3 or below)")
    print("top-k overlap: share of the same tokens chosen at the keep budget (expect >= 0.99)")


if __name__ == "__main__":
    main()
