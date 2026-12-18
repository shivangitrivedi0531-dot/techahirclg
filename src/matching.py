"""Pairwise similarity scoring and compatibility filtering for listings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.features import (
    UNKNOWN,
    detect_specification_conflicts,
    normalize_colour_for_conflict,
)

_SPEC_AGREEMENT_FIELDS: tuple[str, ...] = (
    "variant",
    "ram",
    "storage",
    "size",
    "capacity",
    "wattage",
    "quantity",
    "colour",
    "condition",
)

DEFAULT_MATCH_THRESHOLD = 0.62


@dataclass(frozen=True)
class CandidateMatch:
    """Scored and compatibility-checked candidate listing pair."""

    idx_a: int
    idx_b: int
    score: float
    text_sim: float
    model_sim: float
    spec_sim: float


def _norm_val(value: Any) -> str:
    text = str(value or UNKNOWN).strip()
    return text if text else UNKNOWN


def _model_tokens(model: str) -> set[str]:
    if model == UNKNOWN:
        return set()
    return {tok for tok in model.split() if tok}


def _are_models_compatible(feat_a: Mapping[str, Any], feat_b: Mapping[str, Any]) -> bool:
    """Check whether two listings' model names/numbers can refer to the same product."""
    mn_a = _norm_val(feat_a.get("model_number"))
    mn_b = _norm_val(feat_b.get("model_number"))

    if mn_a != UNKNOWN and mn_b != UNKNOWN and mn_a != mn_b:
        return False

    model_a = _norm_val(feat_a.get("model"))
    model_b = _norm_val(feat_b.get("model"))

    # If one listing has an explicit model number and the other does not,
    # only allow compatibility if their model name tokens overlap (e.g. same series).
    tokens_a = _model_tokens(model_a)
    tokens_b = _model_tokens(model_b)
    if (mn_a != UNKNOWN) != (mn_b != UNKNOWN):
        if not (tokens_a & tokens_b):
            return False

    if model_a != UNKNOWN and model_b != UNKNOWN:
        overlap = tokens_a & tokens_b
        fuzzy_model = fuzz.token_sort_ratio(model_a, model_b)
        if not overlap and fuzzy_model < 75:
            return False

    return True


def are_listings_compatible(
    feat_a: Mapping[str, Any],
    feat_b: Mapping[str, Any],
) -> tuple[bool, dict[str, tuple[str, str]]]:
    """Validate whether two listings in the same brand/category can be merged.

    Checks:
    1. Explicit specification conflicts from ``detect_specification_conflicts``.
    2. Asymmetric qualifiers where absence represents a distinct default state:
       - ``variant``: base model (unknown) vs. pro/plus/max/lite tier.
       - ``quantity``: single unit (unknown) vs. multi-pack (e.g. pack of 2).
       - ``condition``: unspecified condition vs. renewed/used.
    3. Model compatibility so disjoint product lines are never merged.
    """
    if _norm_val(feat_a.get("brand_normalized")) != _norm_val(
        feat_b.get("brand_normalized")
    ):
        return False, {"brand": (_norm_val(feat_a.get("brand_normalized")), _norm_val(feat_b.get("brand_normalized")))}

    if _norm_val(feat_a.get("category_normalized")) != _norm_val(
        feat_b.get("category_normalized")
    ):
        return False, {"category": (_norm_val(feat_a.get("category_normalized")), _norm_val(feat_b.get("category_normalized")))}

    conflicts = detect_specification_conflicts(feat_a, feat_b)
    if conflicts:
        return False, conflicts

    # Asymmetric tier, pack quantity, and condition checks.
    var_a, var_b = _norm_val(feat_a.get("variant")), _norm_val(feat_b.get("variant"))
    if var_a != var_b:
        return False, {"variant": (var_a, var_b)}

    qty_a, qty_b = _norm_val(feat_a.get("quantity")), _norm_val(feat_b.get("quantity"))
    if qty_a != qty_b:
        return False, {"quantity": (qty_a, qty_b)}

    cond_a, cond_b = _norm_val(feat_a.get("condition")), _norm_val(feat_b.get("condition"))
    if cond_a != cond_b and (cond_a in {"renewed", "used"} or cond_b in {"renewed", "used"}):
        return False, {"condition": (cond_a, cond_b)}

    if not _are_models_compatible(feat_a, feat_b):
        return False, {
            "model": (_norm_val(feat_a.get("model")), _norm_val(feat_b.get("model")))
        }

    return True, {}


def _compute_model_similarity(feat_a: Mapping[str, Any], feat_b: Mapping[str, Any]) -> float:
    mn_a = _norm_val(feat_a.get("model_number"))
    mn_b = _norm_val(feat_b.get("model_number"))
    if mn_a != UNKNOWN and mn_b != UNKNOWN and mn_a == mn_b:
        return 1.0

    model_a = _norm_val(feat_a.get("model"))
    model_b = _norm_val(feat_b.get("model"))
    if model_a == UNKNOWN or model_b == UNKNOWN:
        return 0.0
    if model_a == model_b:
        return 1.0

    tokens_a, tokens_b = _model_tokens(model_a), _model_tokens(model_b)
    union = tokens_a | tokens_b
    jaccard = len(tokens_a & tokens_b) / len(union) if union else 0.0
    fuzzy = fuzz.token_sort_ratio(model_a, model_b) / 100.0
    return float(max(jaccard, fuzzy))


def _compute_spec_similarity(
    feat_a: Mapping[str, Any],
    feat_b: Mapping[str, Any],
) -> tuple[float, int]:
    """Compute specification agreement without treating missing fields as matches."""
    matched = 0
    compared = 0
    partial_missing = 0

    for field in _SPEC_AGREEMENT_FIELDS:
        val_a = _norm_val(feat_a.get(field))
        val_b = _norm_val(feat_b.get(field))

        if val_a == UNKNOWN and val_b == UNKNOWN:
            continue
        if val_a == UNKNOWN or val_b == UNKNOWN:
            partial_missing += 1
            continue

        compared += 1
        if field == "colour":
            val_a = normalize_colour_for_conflict(val_a)
            val_b = normalize_colour_for_conflict(val_b)
        if val_a == val_b:
            matched += 1

    if compared == 0 and partial_missing == 0:
        return 0.0, 0

    denom = compared + 0.5 * partial_missing
    return float(matched / denom) if denom > 0 else 0.0, compared


def score_compatible_pairs(
    df: pd.DataFrame,
) -> tuple[list[CandidateMatch], dict[tuple[int, int], float]]:
    """Compute TF-IDF + RapidFuzz + feature scores within brand/category blocks.

    Returns:
        - list of compatible ``CandidateMatch`` pairs
        - lookup map ``(min_idx, max_idx) -> score`` for compatible pairs
    """
    titles = df["title_normalized"].fillna("").tolist()

    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    word_matrix = word_vec.fit_transform(titles)
    char_matrix = char_vec.fit_transform(titles)

    word_sim_matrix = cosine_similarity(word_matrix)
    char_sim_matrix = cosine_similarity(char_matrix)

    records = df.to_dict(orient="records")
    candidates: list[CandidateMatch] = []
    pair_scores: dict[tuple[int, int], float] = {}

    # Block comparisons strictly within the same normalized brand and category.
    grouped_indices = df.groupby(
        ["brand_normalized", "category_normalized"], sort=False
    ).indices

    for indices in grouped_indices.values():
        idx_list = sorted(int(i) for i in indices)
        n = len(idx_list)
        for pos_a in range(n):
            i = idx_list[pos_a]
            feat_a = records[i]
            title_a = titles[i]
            for pos_b in range(pos_a + 1, n):
                j = idx_list[pos_b]
                feat_b = records[j]

                compatible, _ = are_listings_compatible(feat_a, feat_b)
                if not compatible:
                    continue

                title_b = titles[j]
                word_cos = float(np.clip(word_sim_matrix[i, j], 0.0, 1.0))
                char_cos = float(np.clip(char_sim_matrix[i, j], 0.0, 1.0))
                rf_sort = fuzz.token_sort_ratio(title_a, title_b) / 100.0
                rf_set = fuzz.token_set_ratio(title_a, title_b) / 100.0
                rf_sim = 0.65 * rf_sort + 0.35 * rf_set

                text_sim = 0.35 * word_cos + 0.35 * char_cos + 0.30 * rf_sim
                model_sim = _compute_model_similarity(feat_a, feat_b)
                spec_sim, compared_specs = _compute_spec_similarity(feat_a, feat_b)

                if compared_specs > 0:
                    score = 0.45 * text_sim + 0.30 * model_sim + 0.25 * spec_sim
                else:
                    score = 0.60 * text_sim + 0.40 * model_sim

                score = float(np.clip(score, 0.0, 1.0))
                match = CandidateMatch(
                    idx_a=i,
                    idx_b=j,
                    score=score,
                    text_sim=text_sim,
                    model_sim=model_sim,
                    spec_sim=spec_sim,
                )
                candidates.append(match)
                pair_scores[(i, j)] = score

    return candidates, pair_scores
