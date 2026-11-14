"""Which prompt positions to keep. Pure tensor code: the caller passes a function that returns one
layer's K/V for the context tokens, so nothing here depends on vLLM.

Every function returns prompt positions in [0, n):
  - a 1-D tensor (one shared set for all layers and heads), or
  - an (L, H, k) tensor (composite: every layer and head keeps its own top-k).
The question part of the prompt, positions [n_ctx, n), is always kept.
"""
from typing import Callable
import torch

from .config import DIGMConfig
from .scoring import list_scores, norm_scores

CtxKV = Callable[[int], torch.Tensor]   # layer -> (n_ctx, H, 2D) keys then values


def ctx_budget(cfg: DIGMConfig, n_ctx: int, lo: int) -> int:
    b = min(cfg.budget, n_ctx) if cfg.budget > 0 else int(n_ctx * cfg.keep)
    return max(b, lo)


def keep_one(cfg: DIGMConfig, ctx_kv: CtxKV, n_ctx: int, n: int, D: int, dev) -> torch.Tensor:
    """DIGM-one: layer l*'s key norms choose one shared set, plus sinks and the most recent tokens."""
    s = norm_scores(ctx_kv(cfg.lstar)[..., :D], cfg.pool)
    budget = ctx_budget(cfg, n_ctx, cfg.n_sink + 1)
    s[:cfg.n_sink] = float("inf")
    s[-max(int(budget * cfg.recent_frac), 1):] = float("inf")
    keep_ctx = torch.topk(s, budget).indices
    keep = torch.cat([keep_ctx, torch.arange(n_ctx, n, device=dev)])
    return torch.sort(keep).values


def perhead_scores(cfg: DIGMConfig, ctx_kv: CtxKV, L: int, D: int) -> torch.Tensor:
    """(L, H, n_ctx) per-head scores of the context tokens (higher = keep)."""
    kind = cfg.sel.split(":", 1)[1]
    out = []
    for l in range(L):
        x = ctx_kv(l)
        s = list_scores(x[..., :D].transpose(0, 1).float(), x[..., D:].transpose(0, 1).float(), kind)
        if cfg.head_sinks:
            s[:, :cfg.n_sink] = float("inf")
        out.append(s)
    return torch.stack(out)


def keep_perhead(cfg: DIGMConfig, ctx_kv: CtxKV, n_ctx: int, n: int, L: int, H: int, D: int, dev) -> torch.Tensor:
    """Composite: each (layer, head) keeps its own top-k context tokens (same k everywhere, so one block
    table still fits) plus the question. Returns (L, H, k + n - n_ctx)."""
    kind = cfg.sel.split(":", 1)[1]
    budget = ctx_budget(cfg, n_ctx, 1)
    q = torch.arange(n_ctx, n, device=dev)
    out = []
    for l in range(L):
        x = ctx_kv(l)
        s = list_scores(x[..., :D].transpose(0, 1).float(), x[..., D:].transpose(0, 1).float(), kind)
        if cfg.head_sinks:
            s[:, :cfg.n_sink] = float("inf")
        idx = s.topk(budget, dim=-1).indices.sort(dim=-1).values
        out.append(torch.cat([idx, q.unsqueeze(0).expand(H, -1)], dim=-1))
    return torch.stack(out)


def keep_consensus(cfg: DIGMConfig, ctx_kv: CtxKV, n_ctx: int, n: int, L: int, D: int, dev) -> torch.Tensor:
    """DIGM-C: every (layer, head) scores the context; the scores are fused into ONE shared set."""
    kind, fusion = cfg.sel.split("/")
    budget = ctx_budget(cfg, n_ctx, cfg.n_sink + 1)
    sum_z = torch.zeros(n_ctx, device=dev); vote = torch.zeros(n_ctx, device=dev)
    minr = torch.full((n_ctx,), n_ctx, device=dev, dtype=torch.long); M = 0
    ar = torch.arange(n_ctx, device=dev)
    for l in range(L):
        x = ctx_kv(l)
        s = list_scores(x[..., :D].transpose(0, 1).float(), x[..., D:].transpose(0, 1).float(), kind)
        z = (s - s.mean(-1, keepdim=True)) / (s.std(-1, keepdim=True) + 1e-6)
        rank = torch.empty_like(s, dtype=torch.long)
        rank.scatter_(-1, s.argsort(-1, descending=True), ar.expand_as(s).contiguous())
        sum_z += z.sum(0); vote += (rank < budget).sum(0); minr = torch.minimum(minr, rank.min(0).values); M += s.shape[0]
    zm = sum_z / M
    f = zm.clone() if fusion == "mean" else (vote + 0.01 * torch.tanh(zm) if fusion == "vote"
                                             else -minr.float() + 0.5 * vote / (M + 1))
    f[:cfg.n_sink] = float("inf")
    keep = torch.cat([f.topk(budget).indices, torch.arange(n_ctx, n, device=dev)])
    return torch.sort(keep).values


def keep_stream(cfg: DIGMConfig, n_ctx: int, n: int, dev) -> torch.Tensor:
    """StreamingLLM baseline: sinks + the most recent context tokens + the question."""
    budget = ctx_budget(cfg, n_ctx, cfg.n_sink + 1)
    return torch.cat([torch.arange(cfg.n_sink, device=dev),
                      torch.arange(n_ctx - (budget - cfg.n_sink), n, device=dev)])


def select_keep(cfg: DIGMConfig, ctx_kv: CtxKV, n_ctx: int, n: int, L: int, H: int, D: int, dev) -> torch.Tensor:
    if cfg.sel == "one":
        return keep_one(cfg, ctx_kv, n_ctx, n, D, dev)
    if cfg.sel == "stream":
        return keep_stream(cfg, n_ctx, n, dev)
    if cfg.sel.startswith("head:"):
        return keep_perhead(cfg, ctx_kv, n_ctx, n, L, H, D, dev)
    return keep_consensus(cfg, ctx_kv, n_ctx, n, L, D, dev)
