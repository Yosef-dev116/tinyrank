"""Reciprocal Rank Fusion: merge several ranked lists into one."""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]],
    k: int = 60,
) -> list[tuple[Hashable, float]]:
    """Merge ranked lists of ids. Return ``(id, score)`` pairs, best first.

    Each input list is one ranking, best item first. For every list, an item
    at position ``rank`` (counting from 1) earns ``1 / (k + rank)`` points.
    An item's final score is the sum of its points across all lists.

    Only positions matter. The original scores are not used, so you can merge
    lists whose scores are on different scales, such as BM25 scores and
    vector-similarity scores.

    ``k`` softens the gap between the top ranks. The usual value is 60.
    A bigger ``k`` makes rank 1 and rank 5 look more alike.

    Rules:

    * If an id appears twice in one list, only its first (best) position counts.
    * Ids that tie on score keep the order in which they were first seen,
      reading the lists in order from the top.

    Raises:
        ValueError: if ``k`` is zero or negative.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        seen_in_this_list: set[Hashable] = set()
        for position, item in enumerate(ranking, start=1):
            if item in seen_in_this_list:
                continue
            seen_in_this_list.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)

    # sorted() is stable, so ties keep first-seen order (dicts remember insertion order).
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
