"""Stage 1: correctness + accuracy on RULER-4K dev questions, using the digm package.

Per question: Full KV, identity eviction (keep all; must equal Full KV exactly), per-head permuted slots
(must equal Full KV), DIGM at the configured budget, and DIGM without the RoPE fix (first 5 questions).

  python3 benchmarks/stage1.py [model layer gpu_util questions_per_task]
  DIGM_SEL=head:cos DIGM_PERM=1 python3 benchmarks/stage1.py
Writes logs/pkg_stage1_*.json in the same format as the paper script (compare with tests/compare_stage1.py).
"""
import os, json, time, random
from common import parse_args, make_engine, ruler_rows, build_prompt, strict
import torch
from vllm import SamplingParams
from digm import DIGMConfig

MODEL, LSTAR, GPU_UTIL, PER_TASK = parse_args()
SPLIT = os.environ.get("DIGM_SPLIT", "dev")
PERM = os.environ.get("DIGM_PERM", "1") == "1"
DEBUG = os.environ.get("DIGM_DEBUG", "0") == "1"
cfg = DIGMConfig.from_env(lstar=LSTAR)
llm, digm, EAGER = make_engine(MODEL, GPU_UTIL, cfg)
engine, tok = digm.engine, llm.get_tokenizer()


def run(ids, n_ctx, max_new, mode, tag):
    """mode: full | identity | perm | digm | digm_nofix"""
    engine.add_request(tag, {"prompt_token_ids": list(ids)}, SamplingParams(max_tokens=max_new, temperature=0.0))
    n, done, stats, text = len(ids), False, None, None
    for _ in range(max_new + 50):
        outs = engine.step()
        rid = digm.find_rid(tag)
        if rid is not None and stats is None and mode != "full":
            req = digm.sched.requests[rid]
            if req.num_computed_tokens >= n and req.num_output_tokens >= 1:
                if DEBUG:
                    print(f"    [debug] {tag}: n={n} n_ctx={n_ctx} computed={req.num_computed_tokens}", flush=True)
                if mode == "identity":
                    keep = torch.arange(n, device=digm.dev)
                elif mode == "perm":                     # every (layer, head) keeps ALL tokens in its own random order
                    g = torch.Generator(device="cpu").manual_seed(n)
                    keep = torch.stack([torch.stack([torch.randperm(n, generator=g) for _ in range(digm.H)])
                                        for _ in range(digm.L)]).to(digm.dev)
                else:
                    keep = digm.select_keep(rid, n_ctx, n)
                stats = digm.evict(rid, keep, n, use_offset=(mode != "digm_nofix"))
        for o in outs:
            if o.finished and tag in str(o.request_id):
                text, done = o.outputs[0].text, True
        if done:
            break
    if stats is not None:
        digm.offset[stats["idx"]] = 0
    while engine.has_unfinished_requests():
        engine.step()
    return text, stats


samples, _ = ruler_rows(4096, PER_TASK, SPLIT)
res = {"full": [], "identity": [], "digm": [], "digm_nofix": []}
same_identity, same_perm, freed, t0, tasks = 0, 0, [], time.perf_counter(), []
for i, row in enumerate(samples):
    ids, n_ctx = build_prompt(tok, row)
    mx = int(row.get("max_new_tokens", 32))
    a, _ = run(ids, n_ctx, mx, "full", f"q{i}full")
    b, _ = run(ids, n_ctx, mx, "identity", f"q{i}id")
    c, st = run(ids, n_ctx, mx, "digm", f"q{i}digm")
    same_identity += int(a == b); tasks.append(row["task"])
    if PERM:
        pz, _ = run(ids, n_ctx, mx, "perm", f"q{i}perm"); same_perm += int(a == pz)
    res["full"].append(strict(a, row["answer"])); res["identity"].append(strict(b, row["answer"]))
    res["digm"].append(strict(c, row["answer"])); freed.append(st)
    line = (f"  [{i+1:>2}/{len(samples)}] {row['task']:<18} full {res['full'][-1]:.2f} | identity==full {a == b}"
            + (f" | perm==full {a == pz}" if PERM else "")
            + f" | DIGM {res['digm'][-1]:.2f} | kept {st['k']}/{st['n']} | freed {st['freed_blocks']} blocks")
    if i < 5:
        e, _ = run(ids, n_ctx, mx, "digm_nofix", f"q{i}nofix")
        res["digm_nofix"].append(strict(e, row["answer"]))
        line += f" | no-RoPE-fix {res['digm_nofix'][-1]:.2f}"
    print(line, flush=True)

mean = lambda v: sum(v) / max(len(v), 1) * 100


def boot_diff(a, b, B=2000):                     # paired bootstrap over questions, macro over tasks
    rr = random.Random(0); idx_by = {}
    for j, t in enumerate(tasks):
        idx_by.setdefault(t, []).append(j)
    vals = []
    for _ in range(B):
        tot = 0.0
        for t, ix in idx_by.items():
            sm = [rr.choice(ix) for _ in ix]; tot += sum(b[j] - a[j] for j in sm) / len(sm)
        vals.append(tot / len(idx_by) * 100)
    vals.sort(); return vals[int(.025 * B)], vals[int(.975 * B)]


print("\n" + "=" * 92)
print(f" DIGM (package) — {MODEL}, selection={cfg.sel}, keep {cfg.keep:.0%} of the context ({len(samples)} RULER {SPLIT} questions"
      + (", CUDA graphs ON" if not EAGER else "") + ")")
print("=" * 92)
print(f"  identity eviction reproduces Full KV exactly : {same_identity}/{len(samples)}   (must be all)")
if PERM:
    print(f"  per-head PERMUTED slots reproduce Full KV    : {same_perm}/{len(samples)}")
lo, hi = boot_diff(res["full"], res["digm"])
print(f"  evicted minus Full KV: {mean(res['digm']) - mean(res['full']):+.1f} points, 95% CI [{lo:+.1f}, {hi:+.1f}]")
print(f"  strict accuracy  Full KV {mean(res['full']):5.1f} | {cfg.sel} evicted {mean(res['digm']):5.1f} | "
      f"without RoPE fix (first 5) {mean(res['digm_nofix']):5.1f} vs DIGM {mean(res['digm'][:5]):5.1f}")
avg_n = sum(s['n'] for s in freed) / len(freed); avg_k = sum(s['k'] for s in freed) / len(freed)
print(f"  KV tokens per request {avg_n:.0f} -> {avg_k:.0f} | blocks returned to vLLM per request "
      f"{sum(s['freed_blocks'] for s in freed) / len(freed):.0f}")
print(f"  time {time.perf_counter() - t0:.0f}s")
os.makedirs("logs", exist_ok=True)
out = f"logs/pkg_stage1_{MODEL.split('/')[-1]}_{cfg.sel.replace('/', '-').replace(':', '-')}_{SPLIT}_n{len(samples)}" \
      + ("" if EAGER else "_graphs") + ".json"
json.dump({"model": MODEL, "layer": LSTAR, "sel": cfg.sel, "split": SPLIT, "eager": EAGER, "tasks": tasks, "res": res,
           "same_identity": same_identity, "same_perm": same_perm if PERM else None, "freed": freed}, open(out, "w"), indent=2)
print(f"  wrote {out}")
