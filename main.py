from pathlib import Path
import sys
import time

import pandas as pd

from src.features import extract_features_dataframe
from src.grouping import group_listings
from src.preprocessing import preprocess_listings
from src.reporting import validate_outputs, write_dashboard_data, write_outputs

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "listings.csv"
OUTPUT_DIR = ROOT_DIR / "output"
FRONTEND_DATA_DIR = ROOT_DIR / "frontend" / "public" / "data"


def _select_representative_groups(df: pd.DataFrame, target_count: int = 10) -> list[str]:
    """Select up to target_count representative group IDs spanning categories."""
    dup_df = df[df["group_size"] > 1]
    selected: list[str] = []
    seen_categories: set[str] = set()

    for row in dup_df.itertuples(index=False):
        if row.category not in seen_categories and row.group_id not in selected:
            seen_categories.add(row.category)
            selected.append(row.group_id)
            if len(selected) >= target_count:
                return selected

    for pool in (dup_df, df):
        for row in pool.itertuples(index=False):
            if row.group_id not in selected:
                selected.append(row.group_id)
                if len(selected) >= target_count:
                    return selected
    return selected


def main() -> None:
    if not DATA_PATH.exists():
        print(f"Dataset not found at: {DATA_PATH}", file=sys.stderr)
        sys.exit(1)

    start_time = time.perf_counter()

    raw_df = pd.read_csv(DATA_PATH)
    processed_df = preprocess_listings(raw_df)
    featured_df = extract_features_dataframe(processed_df)
    grouped_df, summary = group_listings(featured_df)

    elapsed = time.perf_counter() - start_time
    groups_path, summary_path, summary_payload = write_outputs(
        grouped_df=grouped_df,
        summary=summary,
        execution_time_seconds=elapsed,
        output_dir=OUTPUT_DIR,
    )
    validate_outputs(
        raw_df=raw_df,
        grouped_df=grouped_df,
        summary=summary,
        groups_path=groups_path,
        summary_path=summary_path,
    )
    dashboard_path, _ = write_dashboard_data(
        grouped_df=grouped_df,
        summary=summary,
        execution_time_seconds=elapsed,
        frontend_data_dir=FRONTEND_DATA_DIR,
    )

    print(f"Total listings     : {summary.total_listings}")
    print(f"Distinct products  : {summary.distinct_products}")
    print(f"Duplicate groups   : {summary.duplicate_groups}")
    print(f"Singleton groups   : {summary.singleton_groups}")
    print(
        "Group confidence (heuristic): "
        f"mean={summary.mean_confidence:.4f}, "
        f"min={summary.min_confidence:.4f}, "
        f"max={summary.max_confidence:.4f}"
    )
    print(
        "Confidence buckets : "
        f"{summary_payload['confidence_statistics']['distribution']}"
    )
    print(f"Execution time     : {summary_payload['execution_time_seconds']:.4f}s")
    print(f"Outputs written    : {groups_path}, {summary_path}, {dashboard_path} (validated)")

    print("\n10 representative groups:")
    for gid in _select_representative_groups(grouped_df, target_count=10):
        members = grouped_df[grouped_df["group_id"] == gid]
        conf = members["group_confidence"].iloc[0]
        cat = members["category"].iloc[0]
        print(f"\n[{gid}] ({cat}, size={len(members)}, heuristic_confidence={conf:.4f})")
        for row in members.itertuples(index=False):
            details_str = f" | {row.details}" if row.details else ""
            print(f"  - {row.id}: {row.title}{details_str} (INR {row.price})")


if __name__ == "__main__":
    main()
