"""Output generation and integrity validation for grouping results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.grouping import GroupingSummary


def compute_confidence_distribution(grouped_df: pd.DataFrame) -> dict[str, int]:
    """Bucket distinct group heuristic confidences into fixed intervals."""
    group_confs = grouped_df.drop_duplicates("group_id")["group_confidence"]
    bins = [0.0, 0.5, 0.7, 0.85, 1.01]
    labels = ["<0.50", "0.50-0.69", "0.70-0.84", "0.85-1.00"]
    bucketed = pd.cut(group_confs, bins=bins, labels=labels, right=False)
    counts = bucketed.value_counts().reindex(labels, fill_value=0)
    return {str(label): int(count) for label, count in counts.items()}


def write_outputs(
    grouped_df: pd.DataFrame,
    summary: GroupingSummary,
    execution_time_seconds: float,
    output_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write output/groups.csv and output/summary.json and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    groups_path = output_dir / "groups.csv"
    summary_path = output_dir / "summary.json"

    groups_df = grouped_df[["id", "group_id"]].copy()
    groups_df.to_csv(groups_path, index=False, encoding="utf-8")

    summary_payload: dict[str, Any] = {
        "total_listings": summary.total_listings,
        "distinct_products": summary.distinct_products,
        "duplicate_groups": summary.duplicate_groups,
        "singleton_groups": summary.singleton_groups,
        "confidence_statistics": {
            "note": (
                "Heuristic cohesion/separation scores derived from pairwise "
                "matching scores; not verified ground-truth accuracy."
            ),
            "mean": summary.mean_confidence,
            "min": summary.min_confidence,
            "max": summary.max_confidence,
            "distribution": compute_confidence_distribution(grouped_df),
        },
        "execution_time_seconds": round(execution_time_seconds, 4),
    }

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    return groups_path, summary_path, summary_payload


def write_dashboard_data(
    grouped_df: pd.DataFrame,
    summary: GroupingSummary,
    execution_time_seconds: float,
    frontend_data_dir: Path,
) -> tuple[Path, Path]:
    """Export dashboard-ready JSON and groups.csv for the React frontend."""
    frontend_data_dir.mkdir(parents=True, exist_ok=True)
    dashboard_path = frontend_data_dir / "dashboard.json"
    groups_csv_path = frontend_data_dir / "groups.csv"

    grouped_df[["id", "group_id"]].to_csv(
        groups_csv_path, index=False, encoding="utf-8"
    )

    groups_payload: list[dict[str, Any]] = []
    for gid, grp in grouped_df.groupby("group_id", sort=True):
        listings_list: list[dict[str, Any]] = []
        for row in grp.itertuples(index=False):
            listings_list.append(
                {
                    "id": str(row.id),
                    "seller": str(row.seller),
                    "brand": str(row.brand),
                    "category": str(row.category),
                    "title": str(row.title),
                    "details": str(row.details) if row.details else "",
                    "price": int(row.price),
                    "title_normalized": str(row.title_normalized),
                }
            )

        prices = [item["price"] for item in listings_list]
        groups_payload.append(
            {
                "group_id": str(gid),
                "size": len(listings_list),
                "is_duplicate": len(listings_list) > 1,
                "heuristic_confidence": float(grp["group_confidence"].iloc[0]),
                "brand": listings_list[0]["brand"],
                "category": listings_list[0]["category"],
                "representative_title": listings_list[0]["title"],
                "min_price": min(prices),
                "max_price": max(prices),
                "listings": listings_list,
            }
        )

    payload: dict[str, Any] = {
        "summary": {
            "total_listings": summary.total_listings,
            "distinct_products": summary.distinct_products,
            "duplicate_groups": summary.duplicate_groups,
            "singleton_groups": summary.singleton_groups,
            "confidence_statistics": {
                "note": (
                    "Heuristic confidence derived from pairwise matching scores; "
                    "not verified ground-truth accuracy."
                ),
                "mean": summary.mean_confidence,
                "min": summary.min_confidence,
                "max": summary.max_confidence,
                "distribution": compute_confidence_distribution(grouped_df),
            },
            "execution_time_seconds": round(execution_time_seconds, 4),
        },
        "filters": {
            "brands": sorted(grouped_df["brand"].astype(str).unique().tolist()),
            "categories": sorted(grouped_df["category"].astype(str).unique().tolist()),
        },
        "groups": groups_payload,
    }

    with dashboard_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return dashboard_path, groups_csv_path


def validate_outputs(
    raw_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    summary: GroupingSummary,
    groups_path: Path,
    summary_path: Path,
) -> None:
    """Validate groups.csv and summary.json completeness and consistency."""
    if not groups_path.exists():
        raise FileNotFoundError(f"Missing required output file: {groups_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing required output file: {summary_path}")

    written_groups = pd.read_csv(groups_path, dtype=str)
    if list(written_groups.columns) != ["id", "group_id"]:
        raise ValueError(
            f"Expected columns ['id', 'group_id'], got {list(written_groups.columns)}"
        )

    if len(written_groups) != len(raw_df):
        raise ValueError(
            f"Row count mismatch: expected {len(raw_df)}, got {len(written_groups)}"
        )

    if written_groups["id"].isna().any() or written_groups["group_id"].isna().any():
        raise ValueError("Found missing id or group_id values in groups.csv")

    if (written_groups["group_id"].str.strip() == "").any():
        raise ValueError("Found blank group_id values in groups.csv")

    raw_ids = raw_df["id"].astype(str).tolist()
    out_ids = written_groups["id"].astype(str).tolist()
    if len(set(out_ids)) != len(raw_ids) or set(out_ids) != set(raw_ids):
        raise ValueError("Output IDs do not match original listing IDs 1-to-1")

    with summary_path.open("r", encoding="utf-8") as fh:
        summary_data = json.load(fh)

    if summary_data["total_listings"] != len(raw_df):
        raise ValueError("summary.json total_listings does not match input row count")

    if (
        summary_data["duplicate_groups"] + summary_data["singleton_groups"]
        != summary_data["distinct_products"]
    ):
        raise ValueError("duplicate_groups + singleton_groups != distinct_products")

    unique_groups = written_groups["group_id"].nunique()
    if unique_groups != summary_data["distinct_products"]:
        raise ValueError(
            f"groups.csv unique group count ({unique_groups}) != "
            f"summary.json distinct_products ({summary_data['distinct_products']})"
        )

    group_sizes = grouped_df.groupby("group_id").size()
    actual_dup_groups = int((group_sizes > 1).sum())
    actual_singletons = int((group_sizes == 1).sum())
    if actual_dup_groups != summary.duplicate_groups or actual_singletons != summary.singleton_groups:
        raise ValueError("Grouped DataFrame counts do not match GroupingSummary")

    dist_total = sum(summary_data["confidence_statistics"]["distribution"].values())
    if dist_total != summary_data["distinct_products"]:
        raise ValueError("Confidence distribution counts do not sum to distinct_products")
