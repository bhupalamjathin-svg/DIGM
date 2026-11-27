"""Command line: `digm check` (CPU self-test, no GPU) and `digm demo` (GPU run on RULER prompts)."""
import argparse
import sys
import time


# ----------------------------------------------------------------------------------------------------
def check() -> int:
    """Fast CPU checks of selection, compaction and governor invariants. No GPU, no vLLM, no downloads."""
    import torch

    from .compaction import compact, slots_of
    from .config import DIGMConfig
    from .governor import GovernorConfig, pick_shrink, water_level
    from .selection import select_keep

    fails = 0

    def ok(name, cond):
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")
        fails += not cond

    L, H, D, BS, NB = 4, 4, 16, 16, 40
    torch.manual_seed(0)
    n, n_ctx = 400, 360
    kv = [torch.randn(NB, H, BS, 2 * D) for _ in range(L)]
    block_ids = torch.randperm(NB)[: -(-n // BS)].tolist()
    b, o = slots_of(block_ids, torch.arange(n), BS, "cpu")

    # compaction with keep = everything leaves the request's KV unchanged
    kv2 = [x.clone() for x in kv]
    compact(kv2, block_ids, torch.arange(n), BS, H, "cpu")
    ok("identity compaction leaves the KV unchanged", all(torch.equal(kv[l][b, :, o], kv2[l][b, :, o]) for l in range(L)))

    # per-head permutation: slot j of head h holds what token keep[l, h, j] held before
    g = torch.Generator().manual_seed(1)
    keep = torch.stack([torch.stack([torch.randperm(n, generator=g) for _ in range(H)]) for _ in range(L)])
    kv3 = [x.clone() for x in kv]
    compact(kv3, block_ids, keep, BS, H, "cpu")
    good = True
    for l in range(L):
        before = kv[l][b, :, o]          # (n, H, 2D)
        after = kv3[l][b, :, o]
        for h in range(H):
            good &= torch.equal(after[:, h], before[keep[l, h], h])
    ok("per-head permutation lands every token where it should", good)

    # selection keeps the budget plus the whole question, for every selector
    for sel in ("head:cos", "one", "cos/vote", "stream"):
        cfg = DIGMConfig(sel=sel, keep=0.25, lstar=1)
        k = select_keep(cfg, lambda l: kv[l][b[:n_ctx], :, o[:n_ctx], :], n_ctx, n, L, H, D, "cpu")
        q = torch.arange(n_ctx, n)
        has_q = bool(torch.isin(q, k.reshape(-1, k.shape[-1])[0]).all()) if k.dim() > 1 else bool(torch.isin(q, k).all())
        ok(f"select_keep {sel}: {k.shape[-1]} kept of {n}, question kept", has_q and k.shape[-1] < n)

    # governor never goes below the floor and prefers the request keeping the largest fraction
    recs = {"a": {"n_ctx": 1000, "kc": 1000}, "b": {"n_ctx": 1000, "kc": 400}, "c": {"n_ctx": 1000, "kc": 250}}
    gcfg = GovernorConfig()
    pick = pick_shrink(recs, gcfg)
    ok("governor shrinks the fullest request first", pick == ("a", 875))
    ok("governor stops at the floor", pick_shrink({"c": {"n_ctx": 1000, "kc": 250}}, gcfg) is None)
    f = water_level([{"n": 1100, "n_ctx": 1000}, {"n": 2100, "n_ctx": 2000}], 2000, 16, 128, 0.25)
    ok(f"water level stays in [floor, 1] ({f:.3f})", 0.25 <= f <= 1.0)

    print("PASS" if fails == 0 else f"FAIL ({fails})")
    return 1 if fails else 0


# ----------------------------------------------------------------------------------------------------
def _strict(text, answers, slack=5):
    answers = [answers] if isinstance(answers, str) else list(answers)
    k = sum(len(a.split()) for a in answers) + slack
    head = " ".join((text or "").split()[:k]).lower()
    return sum(a.lower() in head for a in answers) / len(answers)


def demo(args) -> int:
    """Run RULER prompts through vLLM in several modes and print accuracy, kept fraction and time."""
    from datasets import load_dataset
    from vllm import SamplingParams

    from . import DIGMConfig, DIGMRunner, GovernorConfig, make_llm

    max_len = args.max_model_len
    if args.pool_blocks:
        # vLLM refuses to start if one max-length request can't fit in the pool, so cap the length to the pool
        # (one block of headroom). RULER prompts are ~ctx tokens, so this only needs to cover ctx + gen.
        cap = (args.pool_blocks - 1) * 16
        if cap < args.ctx + args.gen + 256:
            print(f"--pool-blocks {args.pool_blocks} is too small for {args.ctx}-token prompts; "
                  f"use at least {(args.ctx + args.gen + 256) // 16 + 2}.")
            return 2
        if cap < max_len:
            print(f"KV pool limited to {args.pool_blocks} blocks: capping max_model_len {max_len} -> {cap}")
            max_len = cap
    llm = make_llm(args.model, max_model_len=max_len, gpu_memory_utilization=args.gpu_util,
                   enforce_eager=True, num_gpu_blocks_override=args.pool_blocks)
    tok = llm.get_tokenizer()
    ds = load_dataset("simonjegou/ruler", str(args.ctx))["test"]
    by_task = {}
    for row in ds:
        by_task.setdefault(row["task"], []).append(row)
    per_task = -(-args.n // len(by_task))
    rows = []
    for task in sorted(by_task):
        rows += by_task[task][:per_task]
    rows = rows[: args.n]
    prompts, n_ctx = [], []
    for row in rows:
        full = tok.apply_chat_template([{"role": "user", "content": row["context"] + "\n\n" + row["question"]}],
                                       tokenize=False, add_generation_prompt=True) + (row.get("answer_prefix") or "")
        cut = full.find(row["context"]) + len(row["context"])
        prompts.append(tok(full, add_special_tokens=False).input_ids)
        n_ctx.append(max(len(tok(full[:cut], add_special_tokens=False).input_ids) - 2, 8))
    sp = SamplingParams(max_tokens=args.gen, temperature=0.0)
    cfg = DIGMConfig(keep=args.keep, sel=args.sel)

    print(f"\nDIGM demo: {args.model}, {len(prompts)} RULER-{args.ctx} prompts, keep={args.keep}, sel={args.sel}"
          + (f", KV pool limited to {args.pool_blocks} blocks" if args.pool_blocks else ""))
    print(f"{'mode':<10} {'accuracy':>9} {'kept':>6} {'time s':>7} {'shrinks':>8} {'preempted':>9}")
    texts = {}
    for mode in args.modes.split(","):
        runner = DIGMRunner(llm, cfg, mode=mode, governor=GovernorConfig())
        t0 = time.perf_counter()
        outs = runner.generate(prompts, sp, n_ctx=n_ctx)
        dt = time.perf_counter() - t0
        texts[mode] = [o["text"] for o in outs]
        acc = sum(_strict(o["text"], r["answer"]) for o, r in zip(outs, rows)) / len(rows) * 100
        kept = sum(o["kept"] for o in outs) / len(outs)
        pre = sum(o["preemptions"] > 0 for o in outs)
        print(f"{mode:<10} {acc:>8.1f}% {kept:>6.2f} {dt:>7.1f} {runner.stats.get('shrinks', 0):>8} {pre:>9}", flush=True)
    rc = 0
    if "full" in texts and "identity" in texts:
        same = sum(a == b for a, b in zip(texts["full"], texts["identity"]))
        print(f"\nidentity eviction reproduces Full KV exactly : {same}/{len(prompts)}")
        rc = 0 if same == len(prompts) else 1
    return rc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="digm", description="DIGM: KV-cache eviction inside vLLM")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="CPU self-test (no GPU, no downloads)")
    d = sub.add_parser("demo", help="GPU run on RULER prompts (needs vLLM, a GPU and `pip install digm-vllm[benchmarks]`)")
    d.add_argument("--model", default="AMead10/Llama-3.2-3B-Instruct-AWQ")
    d.add_argument("--n", type=int, default=16, help="number of prompts")
    d.add_argument("--ctx", type=int, default=4096, help="RULER context length (4096, 8192, 16384, ...)")
    d.add_argument("--gen", type=int, default=64, help="tokens generated per prompt")
    d.add_argument("--keep", type=float, default=0.25, help="static mode: fraction of the context kept")
    d.add_argument("--sel", default="head:cos", help="token selection (head:cos, one, cos/vote, stream)")
    d.add_argument("--modes", default="full,identity,static,elastic", help="comma-separated: full,identity,static,elastic,sens")
    d.add_argument("--pool-blocks", type=int, default=None, help="limit the KV pool to emulate a smaller GPU")
    d.add_argument("--max-model-len", type=int, default=8192)
    d.add_argument("--gpu-util", type=float, default=0.8)
    a = p.parse_args(argv)
    return check() if a.cmd == "check" else demo(a)


if __name__ == "__main__":
    sys.exit(main())
