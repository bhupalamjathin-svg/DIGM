"""Query-free token scores. Higher = more worth keeping. Nothing here touches vLLM."""
import torch
import torch.nn.functional as F


def list_scores(k: torch.Tensor, v: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-head scores. k, v: (H, n, D) float. Returns (H, n).

    cos    KeyDiff-style: low cosine similarity to the head's mean (normalised) key = distinctive = keep
    cnorm  distance from the mean key
    knorm  small key norm = keep
    vk     value norm / key norm
    cosv   z(cos) + z(log value norm)
    """
    if kind == "cos":
        return -F.cosine_similarity(k, F.normalize(k, p=2, dim=-1).mean(1, keepdim=True), dim=-1)
    if kind == "cnorm":
        return (k - k.mean(1, keepdim=True)).norm(dim=-1)
    if kind == "knorm":
        return -k.norm(dim=-1)
    if kind == "vk":
        return v.norm(dim=-1) / (k.norm(dim=-1) + 1e-6)
    if kind == "cosv":
        zs = lambda x: (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
        return zs(list_scores(k, v, "cos")) + zs(v.norm(dim=-1).clamp_min(1e-6).log())
    raise ValueError(f"unknown score kind {kind!r}")


def norm_scores(keys: torch.Tensor, pool: int) -> torch.Tensor:
    """DIGM-one scores from one layer's keys (n, H, D): standardised mean key norm, low norm = keep,
    then max-pooled over a window of `pool` tokens. Returns (n,)."""
    nrm = keys.float().norm(dim=-1).mean(dim=-1)
    s = -(nrm - nrm.mean()) / (nrm.std() + 1e-6)
    return F.max_pool1d(s.view(1, 1, -1), pool, 1, pool // 2).view(-1)
