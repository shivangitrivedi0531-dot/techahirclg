"""Group formation with all-member compatibility validation and heuristic confidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.matching import (
    DEFAULT_MATCH_THRESHOLD,
    CandidateMatch,
    are_listings_compatible,
    score_compatible_pairs,
)


@dataclass(frozen=True)
class GroupingSummary:
    """Summary statistics produced after grouping listings."""

    total_listings: int
    distinct_products: int
    duplicate_groups: int
    singleton_groups: int
    mean_confidence: float
    min_confidence: float
    max_confidence: float


def _pair_key(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def group_listings(
    df: pd.DataFrame,
    score_threshold: float = DEFAULT_MATCH_THRESHOLD,
) -> tuple[pd.DataFrame, GroupingSummary]:
    """Group matching listings while preventing transitive false merges.

    Before two groups are merged, every cross-group member pair is verified for
    specification compatibility and minimum pairwise score linkage.

    Confidence values are heuristic scores derived from pairwise matching scores
    (within-group mean/min cohesion for duplicate groups; separation from nearest
    compatible neighbor for singletons) and do not represent verified accuracy.
    """
    result = df.copy()
    records: list[dict[str, Any]] = result.to_dict(orient="records")
    n = len(records)

    candidates, pair_scores = score_compatible_pairs(result)

    # Sort descending by score, then deterministically by listing IDs.
    eligible_edges: list[CandidateMatch] = sorted(
        (c for c in candidates if c.score >= score_threshold),
        key=lambda c: (
            -c.score,
            str(records[c.idx_a]["id"]),
            str(records[c.idx_b]["id"]),
        ),
    )

    # Track active groups as mapping root_idx -> list[member_idx].
    group_of: list[int] = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    min_cross_link = max(0.45, score_threshold - 0.12)

    for edge in eligible_edges:
        root_a = group_of[edge.idx_a]
        root_b = group_of[edge.idx_b]
        if root_a == root_b:
            continue

        group_a = members[root_a]
        group_b = members[root_b]

        # Validate compatibility and linkage across ALL cross-group pairs to
        # prevent transitive false merges.
        all_compatible = True
        for u in group_a:
            for v in group_b:
                key = _pair_key(u, v)
                if key not in pair_scores:
                    compatible, _ = are_listings_compatible(records[u], records[v])
                    if not compatible:
                        all_compatible = False
                        break
                elif pair_scores[key] < min_cross_link:
                    all_compatible = False
                    break
            if not all_compatible:
                break

        if not all_compatible:
            continue

        # Merge into the smaller root deterministically.
        target_root, source_root = (
            (root_a, root_b) if root_a < root_b else (root_b, root_a)
        )
        for member_idx in members[source_root]:
            group_of[member_idx] = target_root
        members[target_root].extend(members[source_root])
        del members[source_root]

    # Order groups deterministically by minimum listing ID in each group.
    sorted_groups = sorted(
        members.values(),
        key=lambda grp: min(str(records[idx]["id"]) for idx in grp),
    )

    # Precompute nearest compatible neighbor score per listing for singleton confidence.
    max_neighbor_score: dict[int, float] = {i: 0.0 for i in range(n)}
    for (i, j), sc in pair_scores.items():
        if sc > max_neighbor_score[i]:
            max_neighbor_score[i] = sc
        if sc > max_neighbor_score[j]:
            max_neighbor_score[j] = sc

    group_ids = [""] * n
    group_confidences = [0.0] * n
    group_sizes = [1] * n
    width = max(3, len(str(len(sorted_groups))))

    dup_group_count = 0
    singleton_count = 0
    unique_group_confidences: list[float] = []

    for g_num, grp_indices in enumerate(sorted_groups, start=1):
        gid = f"G-{g_num:0{width}d}"
        size = len(grp_indices)

        if size == 1:
            singleton_count += 1
            idx = grp_indices[0]
            # Heuristic: high separation from nearest compatible neighbor -> high confidence.
            confidence = round(max(0.0, 1.0 - max_neighbor_score[idx]), 4)
        else:
            dup_group_count += 1
            pair_vals: list[float] = []
            for p in range(size):
                for q in range(p + 1, size):
                    pair_vals.append(
                        pair_scores.get(_pair_key(grp_indices[p], grp_indices[q]), 0.0)
                    )
            mean_pair = sum(pair_vals) / len(pair_vals)
            min_pair = min(pair_vals)
            confidence = round(0.5 * mean_pair + 0.5 * min_pair, 4)

        unique_group_confidences.append(confidence)
        for idx in grp_indices:
            group_ids[idx] = gid
            group_confidences[idx] = confidence
            group_sizes[idx] = size

    result["group_id"] = group_ids
    result["group_confidence"] = group_confidences
    result["group_size"] = group_sizes

    summary = GroupingSummary(
        total_listings=n,
        distinct_products=len(sorted_groups),
        duplicate_groups=dup_group_count,
        singleton_groups=singleton_count,
        mean_confidence=round(
            sum(unique_group_confidences) / len(unique_group_confidences), 4
        )
        if unique_group_confidences
        else 0.0,
        min_confidence=min(unique_group_confidences) if unique_group_confidences else 0.0,
        max_confidence=max(unique_group_confidences) if unique_group_confidences else 0.0,
    )
    return result, summary
