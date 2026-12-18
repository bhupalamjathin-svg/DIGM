"""CPU backend for DIGM-One selection.

Supports scalar key norms, pool=1 and explicit pinned entries.
"""

import heapq


def evict_one_cpu(items, n_items, budget, pinned=()):

    if not 0 <= budget <= n_items:
        raise ValueError("Invalid memory budget")

    pinned = set(pinned)

    if len(pinned) > budget:
        raise ValueError("Too many pinned entries")

    n_evict = n_items - budget

    if n_evict <= 0:
        return []

    candidates = (
        (entry, norm)
        for entry, norm in items
        if entry not in pinned
    )

    # DIGM-One retains lower-norm keys.
    # Evict the highest-norm candidates.
    removed = heapq.nlargest(
        n_evict,
        candidates,
        key=lambda item: item[1]
    )

    return [entry for entry, _ in removed]
