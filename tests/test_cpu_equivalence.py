"""CPU check (no GPU, no vLLM): the package's scoring, selection and compaction give exactly the same
result as the functions in paper_artifact/digm_vllm_v18.py, on random paged KV tensors.

  python3 tests/test_cpu_equivalence.py
"""
import ast, os, sys, types
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from digm import DIGMConfig
from digm.selection import select_keep
from digm.compaction import compact

# pull the paper's helper functions out of the script without running it
src = open(os.path.join(ROOT, "paper_artifact", "digm_vllm_v18.py")).read()
WANT = {"ctx_budget", "slots_of", "digm_keep", "list_scores", "perhead_keep", "consensus_keep", "stream_keep", "select_keep"}
mod = ast.Module(body=[n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in WANT], type_ignores=[])

L, H, D, BS, NB = 6, 4, 16, 16, 40
torch.manual_seed(0)
fails = 0
for sel in ("head:cos", "head:cnorm", "one", "cos/vote", "cos/mean", "stream"):
    for n, n_ctx in ((400, 360), (517, 480)):
        kv = [torch.randn(NB, H, BS, 2 * D) for _ in range(L)]
        block_ids = torch.randperm(NB)[: -(-n // BS)].tolist()
        g = dict(torch=torch, F=F, kv=kv, L=L, H=H, D=D, BS=BS, dev="cpu", BUDGET=0, KEEP=0.25, N_SINK=4,
                 RECENT_FRAC=0.5, POOL=5, LSTAR=2, SEL=sel, HEAD_SINKS=False, PROXY_ON=False)
        exec(compile(mod, "paper", "exec"), g)
        paper_keep = g["select_keep"](block_ids, n_ctx, n)

        cfg = DIGMConfig(sel=sel, lstar=2)
        from digm.compaction import slots_of
        b, o = slots_of(block_ids, torch.arange(n_ctx), BS, "cpu")
        pkg_keep = select_keep(cfg, lambda l: kv[l][b, :, o, :], n_ctx, n, L, H, D, "cpu")
        same_sel = torch.equal(paper_keep, pkg_keep)

        # compaction: paper's in-place copy vs package
        kv_a = [x.clone() for x in kv]; kv_b = [x.clone() for x in kv]
        k = int(paper_keep.shape[-1])
        db, do = g["slots_of"](block_ids, torch.arange(k))
        if paper_keep.dim() == 1:
            sb, so = g["slots_of"](block_ids, paper_keep)
            for l in range(L):
                tmp = kv_a[l][sb, :, so, :].clone(); kv_a[l][db, :, do, :] = tmp
        else:
            hh = torch.arange(H).unsqueeze(1); dbe, doe = db.unsqueeze(0).expand(H, -1), do.unsqueeze(0).expand(H, -1)
            for l in range(L):
                sb, so = g["slots_of"](block_ids, paper_keep[l])
                tmp = kv_a[l][sb, hh, so, :].clone(); kv_a[l][dbe, hh, doe, :] = tmp
        compact(kv_b, block_ids, pkg_keep, BS, H, "cpu")
        same_kv = all(torch.equal(x, y) for x, y in zip(kv_a, kv_b))
        ok = same_sel and same_kv
        fails += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} sel={sel:<10} n={n} n_ctx={n_ctx} keep {tuple(pkg_keep.shape)} "
              f"selection {'same' if same_sel else 'DIFFERENT'} | compacted KV {'same' if same_kv else 'DIFFERENT'}")
print("PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
