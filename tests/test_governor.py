"""CPU check (no GPU, no vLLM): digm.governor makes the same decisions as the governor in
paper_artifact/digm_vllm_v18.py.

The paper's governor() is run on fake scheduler/pool objects with a fake shrink() that only records the call,
and compared with a loop over digm.governor.pick_shrink on the same requests.

  python3 tests/test_governor.py
"""
import ast
import os
import random
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from digm.governor import GovernorConfig, blocks_needed_next_step, pick_shrink, share25, water_level  # noqa: E402

src = open(os.path.join(ROOT, "paper_artifact", "digm_vllm_v18.py")).read()
WANT = {"share25", "governor", "water_level", "_gen_left"}
mod = ast.Module(body=[n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in WANT], type_ignores=[])

fails = 0
BS = 16


def check(name, ok):
    global fails
    print(f"  {'ok  ' if ok else 'FAIL'} {name}", flush=True)
    fails += not ok


class FakePool:
    def __init__(self, free, total):
        self.free, self.num_gpu_blocks = free, total

    def get_num_free_blocks(self):
        return self.free


def paper_env(free, total, running, waiting, by_index, **knobs):
    sched = types.SimpleNamespace(running=running, waiting=waiting, requests={r.request_id: r for r in running})
    runner = types.SimpleNamespace(req_states=types.SimpleNamespace(req_id_to_index=by_index))
    calls = []
    pool = FakePool(free, total)

    def shrink(rid, m, new_kc):
        calls.append((rid, new_kc))
        freed = max(0, (m["kc"] - new_kc) // BS)
        m["kc"] = new_kc
        return freed

    g = dict(torch=torch, time=__import__("time"), sched=sched, runner=runner, pool=pool, BS=BS, shrink=shrink,
             FLOOR=0.25, STEP=0.125, POLICY="fair", SENS_FLOOR=0.125, WL_SCOPE="all", WL_RESERVE="max", WL_ALPHA=1.0)
    g.update(knobs)
    exec(compile(mod, "paper", "exec"), g)
    torch.cuda.synchronize = lambda: None
    return g, calls


# ---- share25 ----
for seed in range(5):
    torch.manual_seed(seed)
    S = torch.randn(4, 8, 300)
    g, _ = paper_env(0, 10, [], [], {})
    check(f"share25 seed={seed}", abs(g["share25"](S) - share25(S)) < 1e-9)

# ---- water level ----
rng = random.Random(0)
for trial in range(20):
    meta = {}
    for j in range(rng.randint(1, 8)):
        n_ctx = rng.randint(200, 4000)
        meta[f"r{j}"] = {"n": n_ctx + rng.randint(10, 80), "n_ctx": n_ctx, "added": True, "fin": None, "rid": None}
    pool_blocks = rng.randint(100, 2000)
    g, _ = paper_env(0, pool_blocks, [], [], {})
    want = g["water_level"](meta, 128)
    got = water_level(meta.values(), (pool_blocks - 1) * BS, BS, 128, 0.25)
    check(f"water_level trial={trial}", abs(want - got) < 1e-12)

# ---- governor decisions ----
for trial in range(40):
    rng = random.Random(100 + trial)
    sens_mode = trial % 2 == 1
    policy = "fair" if trial % 4 < 2 else "largest"
    use_fstar = trial % 3 == 0
    running, by_index, meta_paper, meta_pkg = [], {}, {}, {}
    for j in range(rng.randint(2, 7)):
        rid = f"req{j}"
        n_ctx = rng.randint(300, 3000)
        kc = rng.randint(n_ctx // 3, n_ctx)
        computed = kc + rng.randint(20, 200)
        req = types.SimpleNamespace(request_id=rid, num_computed_tokens=computed, num_output_tokens=rng.randint(0, 3))
        running.append(req)
        by_index[rid] = j
        sens = rng.random() if (sens_mode and rng.random() < 0.8) else None
        m = {"n_ctx": n_ctx, "kc": kc, "fin": None, "sens": sens}
        meta_paper[rid] = dict(m)
        meta_pkg[rid] = dict(m)
    waiting = [types.SimpleNamespace(prompt_token_ids=[0] * rng.randint(100, 2000))] if rng.random() < 0.7 else []
    free = rng.randint(0, 60)
    fstar = rng.uniform(0.3, 0.9) if use_fstar else None

    g, calls_paper = paper_env(free, 4000, running, waiting, by_index, POLICY=policy)
    g["governor"](meta_paper, {"floor_hit": 0, "ms": [], "shrinks": 0}, fstar, sens=sens_mode)

    # package loop, written the way DIGMRunner uses it
    cfg = GovernorConfig(policy=policy)
    need = blocks_needed_next_step((r.num_computed_tokens for r in running),
                                   len(waiting[0].prompt_token_ids) if waiting else None, BS)
    calls_pkg, f = [], free
    for _ in range(cfg.max_shrinks_per_step):
        if f >= need:
            break
        eligible = {rid: m for rid, m in meta_pkg.items() if next(r for r in running if r.request_id == rid).num_output_tokens >= 1}
        pick = pick_shrink(eligible, cfg, sensitivity=sens_mode, fstar=fstar,
                           population_sens=[m.get("sens") for m in meta_pkg.values()])
        if pick is None:
            break
        rid, new_kc = pick
        calls_pkg.append((rid, new_kc))
        f += max(0, (meta_pkg[rid]["kc"] - new_kc) // BS)
        meta_pkg[rid]["kc"] = new_kc
    check(f"governor trial={trial} (sens={sens_mode}, {policy}, fstar={fstar is not None}): {len(calls_paper)} shrinks",
          calls_paper == calls_pkg)

print("PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
