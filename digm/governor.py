"""Memory governor: decide, before each engine step, whether running requests must give back KV memory.

The decision logic is plain Python on small per-request records, so it can be tested without a GPU.
The engine side (scoring and compacting a request's KV) is DIGMvLLM.shrink in vllm_integration.py.
Defaults match paper_artifact/digm_vllm_v18.py.

A request record is a dict with at least
  n_ctx   context tokens of the prompt (the part that may be evicted)
  kc      context tokens it currently keeps (starts at n_ctx)
  sens    optional sensitivity (share25); None until measured
and the governor works on records of requests that are running and have produced at least one token.
"""
from dataclasses import dataclass
from typing import Iterable, Optional

import torch


@dataclass
class GovernorConfig:
    floor: float = 0.25        # never keep less than this fraction of a request's context
    step: float = 0.125        # shrink one request by this fraction of its context at a time
    policy: str = "fair"       # "fair": the request keeping the largest fraction first | "largest": most tokens first
    sens_floor: float = 0.125  # sensitivity mode: tolerant requests (below the median) may go down to this fraction
    min_tokens: int = 16       # never keep fewer context tokens than this
    max_shrinks_per_step: int = 64


def share25(S: torch.Tensor) -> float:
    """Query-free sensitivity of a request: share of its (min-shifted) per-head score mass held by the top 25% of
    tokens, averaged over layers and heads. High = sensitive to eviction. S: (..., n) per-head token scores."""
    S = S.float()
    n = S.shape[-1]
    k = max(n // 4, 1)
    sh = S - S.min(-1, keepdim=True).values
    return (sh.topk(k, dim=-1).values.sum(-1) / (sh.sum(-1) + 1e-6)).mean().item()


def blocks_needed_next_step(running_computed: Iterable[int], waiting_prompt_len: Optional[int], block_size: int) -> int:
    """Free blocks the next step needs: one decode token per running request (a new block when it starts one),
    plus the next waiting request's prompt, plus a margin of 2."""
    need = 2
    for computed in running_computed:
        if (int(computed) + 1) % block_size == 1:
            need += 1
    if waiting_prompt_len is not None:
        need += -(-(waiting_prompt_len + 1) // block_size)
    return need


def water_level(active: Iterable[dict], pool_tokens: int, block_size: int, max_new: int, floor: float,
                alpha: float = 1.0) -> float:
    """Fraction f of its context each active request can keep if all of them must fit in the pool at once,
    together with their question and generation reservation:
        f = (alpha * pool - margin - sum(q + gen)) / sum(ctx)
    Each record needs n (prompt tokens) and n_ctx; gen_left (tokens still to generate) defaults to max_new."""
    act = list(active)
    if not act:
        return 1.0
    pool_tok = alpha * pool_tokens
    fixed = sum((m["n"] - m["n_ctx"]) + m.get("gen_left", max_new) + 2 * block_size for m in act) + 32 * block_size
    ctx = sum(m["n_ctx"] for m in act)
    return max(floor, min(1.0, (pool_tok - fixed) / max(ctx, 1)))


def _floor_tokens(m: dict, frac: float, cfg: GovernorConfig) -> int:
    return max(int(m["n_ctx"] * frac), cfg.min_tokens)


def pick_shrink(records: dict, cfg: GovernorConfig, sensitivity: bool = False, fstar: Optional[float] = None,
                population_sens: Optional[Iterable[float]] = None):
    """Choose the next request to shrink and its new context size.

    records: request id -> record, only for requests that may be shrunk now (running, at least one output token).
    population_sens: sensitivities of every unfinished request, used for the median in sensitivity mode
        (defaults to the sensitivities in records).
    Returns (request_id, new_kc), or None when every request is already at its floor.
    """
    tolerant = {}
    if sensitivity:
        pop = population_sens if population_sens is not None else (m.get("sens") for m in records.values())
        known = sorted(x for x in pop if x is not None)
        med = known[len(known) // 2] if known else None
        for rid, m in records.items():
            tolerant[rid] = m.get("sens") is not None and med is not None and m["sens"] < med

    cands = []
    for rid, m in records.items():
        frac = cfg.sens_floor if tolerant.get(rid) else cfg.floor
        floor = _floor_tokens(m, frac, cfg)
        if m["kc"] > floor:
            cands.append((rid, m, floor))
    if not cands:
        return None
    if sensitivity and any(tolerant.get(c[0]) for c in cands):      # squeeze tolerant requests first
        cands = [c for c in cands if tolerant.get(c[0])]
    if cfg.policy == "fair":
        key = lambda c: c[1]["kc"] / c[1]["n_ctx"]
    else:
        key = lambda c: c[1]["kc"]
    rid, m, floor = max(cands, key=key)
    new_kc = max(floor, int(m["kc"] - cfg.step * m["n_ctx"]))
    if fstar is not None:                                            # jump to the water level in one shrink
        new_kc = max(floor, min(new_kc, int(fstar * m["n_ctx"])))
    return rid, new_kc
