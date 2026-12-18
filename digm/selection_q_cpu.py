"""CPU backend for DIGM-Q-style statistical score fusion."""

import math

if __package__:
    from .selection_cpu import evict_one_cpu
else:
    from selection_cpu import evict_one_cpu


def evict_q_cpu(
    rows,
    n_items,
    budget,
    pinned,
    q_weight=1.0
):

    # rows() yields (entry, key_norm, query_relevance).

    if q_weight == 0:

        return evict_one_cpu(
            ((key, norm) for key, norm, q in rows()),
            n_items,
            budget,
            pinned
        )

    sum_n = 0.0
    sum_n2 = 0.0

    sum_q = 0.0
    sum_q2 = 0.0

    count = 0

    for key, norm, q in rows():

        sum_n += norm
        sum_n2 += norm * norm

        sum_q += q
        sum_q2 += q * q

        count += 1

    assert count == n_items

    denom = max(count - 1, 1)

    std_n = math.sqrt(max(
        0.0,
        (sum_n2 - sum_n**2/count) / denom
    ))

    std_q = math.sqrt(max(
        0.0,
        (sum_q2 - sum_q**2/count) / denom
    ))

    def fused():

        for key, norm, q in rows():

            # Ranking equivalent to:
            # -z(norm) + q_weight * z(query).
            # Constant mean terms can be omitted.

            rank_key = (
                norm / (std_n + 1e-6)
                - q_weight * q / (std_q + 1e-6)
            )

            yield key, rank_key

    return evict_one_cpu(
        fused(),
        n_items,
        budget,
        pinned
    )
