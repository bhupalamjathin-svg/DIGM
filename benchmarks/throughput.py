"""Throughput: N RULER-4K prompts submitted at once, each generating GEN tokens. Full KV vs DIGM
(each request evicted right after its prefill). Uses the digm package.

  python3 benchmarks/throughput.py [model layer gpu_util]
  DIGM_NREQ=32 DIGM_GEN=128 DIGM_SEL=head:cos python3 benchmarks/throughput.py
"""
import os, json, time
from common import parse_args, make_engine, ruler_by_task, build_prompt
import torch
from vllm import SamplingParams
from digm import DIGMConfig

MODEL, LSTAR, GPU_UTIL, _ = parse_args()
NREQ = int(os.environ.get("DIGM_NREQ", "32"))
GEN = int(os.environ.get("DIGM_GEN", "128"))
cfg = DIGMConfig.from_env(lstar=LSTAR)
llm, digm, EAGER = make_engine(MODEL, GPU_UTIL, cfg)
engine, sched, tok = digm.engine, digm.sched, llm.get_tokenizer()

PREEMPTED = []                                       # every preemption vLLM makes
_inner = sched._preempt_request
def _count(request, timestamp, *a, **kw):
    PREEMPTED.append(request.request_id)
    return _inner(request, timestamp, *a, **kw)
sched._preempt_request = _count


def maybe_evict(rid, m, ev_ms):
    """Evict once after the prompt is computed; again after a restored preemption's re-prefill."""
    req = sched.requests[rid]
    st = digm.evicted.get(rid)
    if m["ev"] and not (st is not None and st["needs"]):
        return
    if req.num_computed_tokens >= m["n"] and req.num_output_tokens >= 1 and rid in digm.runner.req_states.req_id_to_index:
        torch.cuda.synchronize(); te = time.perf_counter()
        digm.evict(rid, digm.select_keep(rid, m["n_ctx"], m["n"]), m["n"])
        torch.cuda.synchronize(); ev_ms.append((time.perf_counter() - te) * 1000)
        m["ev"] = True


def bench(mode, prompts, max_new):
    meta, tag_of, pre0 = {}, {}, len(PREEMPTED)
    for j, (ids, n_ctx) in enumerate(prompts):
        tag = f"{mode}{cfg.preempt_mode[0]}B{j}X"
        meta[tag] = {"n": len(ids), "n_ctx": n_ctx, "ev": False, "rid": None}
        engine.add_request(tag, {"prompt_token_ids": list(ids)},
                           SamplingParams(max_tokens=max_new, temperature=0.0, ignore_eos=True))
    torch.cuda.synchronize(); t0 = time.perf_counter()
    gen, max_running, ev_ms = 0, 0, []
    while engine.has_unfinished_requests():
        outs = engine.step()
        max_running = max(max_running, len(sched.running))
        for o in outs:
            if o.finished:
                gen += len(o.outputs[0].token_ids)
                tg = next((t for t in meta if t in str(o.request_id)), None)
                if tg and meta[tg]["rid"] is not None:
                    digm.release(meta[tg]["rid"])
        for rid in list(sched.requests):
            tg = tag_of.get(rid) or next((t for t in meta if t in str(rid)), None)
            if tg is None:
                continue
            tag_of[rid] = tg; meta[tg]["rid"] = rid
            if mode == "digm":
                maybe_evict(rid, meta[tg], ev_ms)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    digm.offset.zero_()
    return {"wall_s": wall, "gen_tokens": gen, "tok_s": gen / wall, "max_running": max_running,
            "evict_ms": (sum(ev_ms) / len(ev_ms)) if ev_ms else 0.0, "evictions": len(ev_ms),
            "preemptions": len(PREEMPTED) - pre0,
            "preempted_after_evict": sum(digm.evicted[m["rid"]]["preempts"] for m in meta.values() if m["rid"] in digm.evicted)}


by_task = ruler_by_task(4096)
per_task = -(-NREQ // len(by_task))
import random
rng = random.Random(42); rows = []
for task in sorted(by_task):
    r = by_task[task]; rng.shuffle(r); rows += r[:per_task]
prompts = [build_prompt(tok, r) for r in rows[:NREQ]]
bench("full", prompts[:2], 8); bench("digm", prompts[:2], 8)          # warm-up
res = {}
for mode in ("full", "digm"):
    res[mode] = bench(mode, prompts, GEN)
    print(f"  {mode:<5} wall {res[mode]['wall_s']:6.1f} s | {res[mode]['tok_s']:6.1f} generated tok/s | max running "
          f"{res[mode]['max_running']:>3} | eviction {res[mode]['evict_ms']:5.1f} ms/request", flush=True)
print("\n" + "=" * 92)
print(f" THROUGHPUT (package) — {MODEL}, selection={cfg.sel}, {NREQ} requests x ~{sum(len(p[0]) for p in prompts) // NREQ} "
      f"prompt tokens, {GEN} generated each")
print("=" * 92)
for m, name in (("full", "Full KV"), ("digm", "DIGM   ")):
    print(f"  {name} : {res[m]['tok_s']:6.1f} tok/s, up to {res[m]['max_running']} requests at once, "
          f"{res[m]['wall_s']:.1f} s total, preemptions {res[m]['preemptions']}")
print(f"  speed-up {res['digm']['tok_s'] / res['full']['tok_s']:.2f}x | eviction cost {res['digm']['evict_ms']:.1f} ms per request (once)")
os.makedirs("logs", exist_ok=True)
json.dump({"model": MODEL, "sel": cfg.sel, "gen": GEN, "nreq": NREQ, "eager": EAGER, "throughput": res},
          open(f"logs/pkg_throughput_{MODEL.split('/')[-1]}_gen{GEN}_n{NREQ}.json", "w"), indent=2)
