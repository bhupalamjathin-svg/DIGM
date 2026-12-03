# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Scoring cost at the same retained-KV budget: DIGM-Q (one layer) vs SnapKV-style (every layer).

Answers "if the main benefit is scoring a single layer, how big is it?" in isolation, with the model's real
shapes and no engine noise. Both methods see post-RoPE keys from the cache and the last W post-RoPE queries
of the prompt; both keep the same number of tokens. Timed with CUDA events, after warm-up, median of N reps.

  q_capture  copy the last W query rows out of the fused QKV activations (1 layer vs L layers)
  score      window attention softmax(Q_w K^T / sqrt(d)) summed over the window and query-head group,
             max-pool, top-k (SnapKV: per layer and KV head; DIGM-Q: one layer, one shared keep set)
  total      q_capture + score, per request

Two implementations of the same scoring rule are timed:
  torch   plain PyTorch reference (unfused; overstates absolute cost, the ratio is what matters)
  rocket  TRT-LLM's own RocketKV prefill kernels (qk split, Triton bmm/softmax, indexer_topk_prefill):
          the fused path the engine already ships, so the absolute numbers are representative

For context it also times one dense causal attention over the prompt for one layer (SDPA), so the scoring
cost can be read as a fraction of prefill attention. It does not include the compaction kernel (that cost is
identical when the keep set is shared; per-layer/per-head keep sets use the same kernel with more decision
rows) or anything outside attention.

  python3 digm_score_cost.py --model Qwen/Qwen3-1.7B --lengths 4096,8192,16384,32768 --budget 0.25
"""
import argparse
import json

import torch
import torch.nn.functional as F


RK = None


def shapes(model):
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model)
    c = c.get_text_config() if hasattr(c, "get_text_config") else c
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, hd


def window_scores(q_win, k, pool):
    """q_win [Hq, W, D], k [Hkv, P, D] -> per-KV-head token scores [Hkv, P] (SnapKV observation window)."""
    Hq, W, D = q_win.shape
    Hkv, P, _ = k.shape
    g = Hq // Hkv
    att = torch.einsum("hwd,hpd->hwp", q_win.reshape(Hkv, g * W, D).float(), k.float()) / D ** 0.5
    # causal inside the window: window query i (absolute P-W+i) must not see keys after it
    pos_q = torch.arange(P - W, P, device=k.device).repeat(g)
    att.masked_fill_(torch.arange(P, device=k.device)[None, None, :] > pos_q[None, :, None], float("-inf"))
    s = att.softmax(-1).sum(1)                                     # [Hkv, P]
    return F.max_pool1d(s[:, None], pool, 1, pool // 2)[:, 0]


def load_rocket():
    for mod in ("tensorrt_llm._torch.attention.backends.sparse.rocket.kernels",
                "tensorrt_llm._torch.attention_backend.sparse.rocket.kernels",
                "tensorrt_llm._torch.attention_backend.sparse.kernels"):
        try:
            import importlib
            return importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001
            err = e
    print(f"[score-cost] RocketKV kernels not importable ({err}); skipping the rocket implementation", flush=True)
    return None


def timed(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--budget", type=float, default=0.25, help="kept fraction of the prompt (same for both)")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--pool", type=int, default=7)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--impl", default="both", choices=["torch", "rocket", "both"])
    a = ap.parse_args()
    L, Hq, Hkv, D = shapes(a.model)
    global RK
    RK = load_rocket() if a.impl in ("rocket", "both") else None
    dev, dt = "cuda", torch.bfloat16
    W = a.window
    print(f"[score-cost] {a.model}: {L} layers, {Hq} q heads, {Hkv} kv heads, head dim {D}; window {W}, "
          f"keep {a.budget:.0%}; GPU {torch.cuda.get_device_name()}", flush=True)
    rows = []
    for P in [int(x) for x in a.lengths.split(",")]:
        n_keep = int(P * a.budget)
        try:
            # one layer's fused QKV activations for the prompt, and the post-RoPE K cache
            qkv = torch.randn(P, (Hq + 2 * Hkv) * D, device=dev, dtype=dt)
            ks = [torch.randn(Hkv, P, D, device=dev, dtype=dt) for _ in range(L)]
            buf = torch.empty(L, W, Hq * D, device=dev, dtype=dt)
            q_full = torch.randn(1, Hq, P, D, device=dev, dtype=dt)
            k_full = torch.randn(1, Hkv, P, D, device=dev, dtype=dt).repeat_interleave(Hq // Hkv, 1)
        except torch.OutOfMemoryError:
            print(f"[score-cost] P={P}: out of memory, skipped", flush=True)
            break
        qw = qkv[P - W:, : Hq * D]

        def cap(nl):
            def f():
                for l in range(nl):
                    buf[l].copy_(qw)
            return f

        def snap():                              # every layer, per KV head top-k
            for l in range(L):
                s = window_scores(buf[l].view(W, Hq, D).transpose(0, 1), ks[l], a.pool)
                torch.topk(s, n_keep, dim=-1)

        def digmq():                             # one layer, one shared keep set
            l = L // 2
            s = window_scores(buf[l].view(W, Hq, D).transpose(0, 1), ks[l], a.pool).mean(0)
            torch.topk(s, n_keep)

        attn = lambda: F.scaled_dot_product_attention(q_full, k_full, k_full, is_causal=True)
        attn_ms = timed(attn, max(a.reps // 4, 3))
        impls = []
        if a.impl in ("torch", "both"):
            impls.append(("torch", snap, digmq, timed(cap(L), a.reps), timed(cap(1), a.reps)))
        if a.impl in ("rocket", "both") and RK is not None:
            i32 = dict(dtype=torch.int32, device=dev)
            lens, cum, valid = torch.tensor([P], **i32), torch.tensor([0, P], **i32), torch.tensor([0], **i32)
            koff, qcu, kcu = torch.tensor([0], **i32), torch.tensor([0, W], **i32), torch.tensor([0, P - W], **i32)
            starts1, ends1 = torch.zeros(1, **i32), torch.tensor([P - W], **i32)
            startsH, endsH = torch.zeros(Hkv, **i32), torch.full((Hkv,), P - W, **i32)
            k_pref = n_keep - W                     # RocketKV always keeps the window; select the rest

            def rk_scores():
                qwin, kctx = RK.triton_rocket_qk_split(qkv, lens, cum, valid, koff, P - W, Hq, Hkv, D, W, 1)
                sc = RK.triton_bmm(qwin, kctx, qcu, kcu, 1, causal=False)
                sc = RK.triton_softmax(sc, kcu, 1)
                sc = sc.view(Hkv, Hq // Hkv, W, -1).sum(dim=(1, 2))
                sc = RK.triton_flatten_to_batch(sc, kcu, 1, P - W)
                return F.max_pool1d(sc, kernel_size=a.pool, padding=a.pool // 2, stride=1)   # [1, Hkv, P-W]

            outH = torch.empty((Hkv, k_pref), **i32)
            out1 = torch.empty((1, k_pref), **i32)
            use_op = [True]

            def topk(sc, starts, ends, out):
                if use_op[0]:
                    try:
                        torch.ops.trtllm.indexer_topk_prefill(sc, starts, ends, out, k_pref)
                        return
                    except Exception as e:  # noqa: BLE001  (e.g. k above the op's limit)
                        print(f"[score-cost] indexer_topk_prefill unavailable for k={k_pref} ({e.__class__.__name__}); "
                              f"using torch.topk for both methods", flush=True)
                        use_op[0] = False
                out.copy_(torch.topk(sc, k_pref, dim=-1).indices)

            def rk_snap():                          # every layer, per KV head (what RocketKV runs at prefill)
                for _ in range(L):
                    sc = rk_scores().reshape(Hkv, -1).float().contiguous()
                    topk(sc, startsH, endsH, outH)
                    torch.sort(outH, dim=-1)

            def rk_digmq():                         # one layer, one shared keep set
                sc = rk_scores().reshape(Hkv, -1).float().mean(0, keepdim=True).contiguous()
                topk(sc, starts1, ends1, out1)
                torch.sort(out1, dim=-1)
            # rocket reads Q straight from the fused QKV activation (no separate capture copy)
            try:
                impls.append(("rocket", rk_snap, rk_digmq, 0.0, 0.0))
                timed(rk_snap, 1, warm=1)           # compile / validate once (also settles the top-k path)
                timed(rk_digmq, 1, warm=1)
            except Exception as e:  # noqa: BLE001
                impls.pop()
                print(f"[score-cost] rocket kernels failed at P={P}: {e!r}", flush=True)
        for name, fs, fd, cs, cd in impls:
            r = dict(P=P, keep=n_keep, impl=name, cap_snap_ms=cs, cap_digmq_ms=cd,
                     score_snap_ms=timed(fs, a.reps), score_digmq_ms=timed(fd, a.reps), attn_1layer_ms=attn_ms)
            r["prefill_attn_all_layers_ms"] = attn_ms * L
            r["snap_total_ms"] = r["cap_snap_ms"] + r["score_snap_ms"]
            r["digmq_total_ms"] = r["cap_digmq_ms"] + r["score_digmq_ms"]
            rows.append(r)
            print(f"[score-cost] {name:6s} P={P:6d}  capture {r['cap_snap_ms']:.3f} vs {r['cap_digmq_ms']:.3f} ms  "
                  f"score {r['score_snap_ms']:.2f} vs {r['score_digmq_ms']:.2f} ms  "
                  f"(prefill attention, all layers: {r['prefill_attn_all_layers_ms']:.1f} ms)", flush=True)
        del qkv, ks, buf, q_full, k_full
        torch.cuda.empty_cache()

    print(f"\n=== scoring cost per request, same budget ({a.budget:.0%}), {a.model}, W={W} ===")
    print(f"{'impl':>7s}{'prompt':>8s}{'SnapKV-style':>14s}{'DIGM-Q':>10s}{'saved':>10s}{'prefill attn':>14s}"
          f"{'SnapKV %':>10s}{'DIGM-Q %':>10s}")
    for r in rows:
        pa = r["prefill_attn_all_layers_ms"]
        print(f"{r['impl']:>7s}{r['P']:>8d}{r['snap_total_ms']:>11.2f} ms{r['digmq_total_ms']:>7.2f} ms"
              f"{r['snap_total_ms'] - r['digmq_total_ms']:>7.2f} ms{pa:>11.1f} ms"
              f"{100 * r['snap_total_ms'] / pa:>9.2f}%{100 * r['digmq_total_ms'] / pa:>9.2f}%")
    print("(% = scoring cost relative to causal attention over the prompt in all layers; full prefill also has "
          "QKV/MLP GEMMs, so the share of TTFT is smaller still)")
    with open(f"score_cost_{a.model.split('/')[-1]}.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
