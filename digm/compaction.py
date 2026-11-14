"""Move kept tokens' K/V to the first slots of a request's own blocks (paged KV layout).

vLLM's KV tensor per layer has shape (num_blocks, H, block_size, 2D): keys in [..., :D], values in [..., D:].
Keys are stored after RoPE, so a kept token's slot can change freely; positions are fixed separately.
"""
import torch


def slots_of(block_ids, idx: torch.Tensor, block_size: int, dev):
    """(block, offset) of token positions `idx` in a request whose blocks are `block_ids`."""
    mx = int(idx.max()) if idx.numel() else 0
    if mx // block_size >= len(block_ids):           # clear error instead of a CUDA index assert
        raise RuntimeError(f"slot out of range: token {mx} needs block {mx // block_size}, request has "
                           f"{len(block_ids)} blocks (= {len(block_ids) * block_size} slots)")
    b = torch.as_tensor(block_ids, device=dev, dtype=torch.long)
    return b[idx // block_size], idx % block_size


@torch.no_grad()
def compact(kv, block_ids, keep: torch.Tensor, block_size: int, H: int, dev) -> torch.Tensor:
    """Copy kept K/V into slots 0..k-1 in every layer (gather first, then write).

    keep: 1-D (shared set) or (L, H, k) (composite: slot j of head h holds that head's j-th kept token).
    Returns the positions whose token ids represent the kept tokens (any consistent list; the model
    never reads token ids of already-computed tokens).
    """
    k = int(keep.shape[-1])
    db, do = slots_of(block_ids, torch.arange(k, device=dev), block_size, dev)
    if keep.dim() == 1:
        sb, so = slots_of(block_ids, keep, block_size, dev)
        for l in range(len(kv)):
            tmp = kv[l][sb, :, so, :].clone()
            kv[l][db, :, do, :] = tmp
        return keep
    hh = torch.arange(H, device=dev).unsqueeze(1)
    dbe, doe = db.unsqueeze(0).expand(H, -1), do.unsqueeze(0).expand(H, -1)
    for l in range(len(kv)):
        sb, so = slots_of(block_ids, keep[l], block_size, dev)       # (H, k)
        tmp = kv[l][sb, hh, so, :].clone()                            # (H, k, 2D)
        kv[l][dbe, hh, doe, :] = tmp
    return keep[0, 0]
