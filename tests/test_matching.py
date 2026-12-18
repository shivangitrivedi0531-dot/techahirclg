"""Unit tests for preprocessing, feature extraction, matching, and grouping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.features import extract_features_dataframe
from src.grouping import group_listings
from src.preprocessing import preprocess_listings
from src.reporting import validate_outputs, write_outputs


def _run_pipeline_on_rows(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    processed = preprocess_listings(df)
    featured = extract_features_dataframe(processed)
    grouped, _ = group_listings(featured)
    return grouped


class TestDuplicateListingMatching(unittest.TestCase):
    """Tests covering matching precision, recall on noisy titles, and group safety."""

    def test_reordered_titles_and_spelling_variations_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "5G Smartphone Nexa P8 - 8GB 256GB | Midnight Black | Original",
                    "details": "",
                    "price": 18500,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexaa P8 Black 8GB RAM, 256GB Storage 5G Smartphoen - Best Price",
                    "details": "",
                    "price": 18900,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 1)

    def test_different_model_numbers_do_not_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexa P7 5G Smartphone (8GB/256GB, Black)",
                    "details": "",
                    "price": 18500,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexa P8 5G Smartphone (8GB/256GB, Black)",
                    "details": "",
                    "price": 19500,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 2)

    def test_base_versus_pro_and_lite_variants_do_not_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexa P7 5G Smartphone (8GB/256GB, Black)",
                    "details": "",
                    "price": 20000,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexa P7 Pro 5G Smartphone (8GB/256GB, Black)",
                    "details": "",
                    "price": 26000,
                },
                {
                    "id": "T-3",
                    "seller": "S3",
                    "brand": "Auralis",
                    "category": "Audio",
                    "title": "Auralis Buds 3 Wireless Earbuds",
                    "details": "Lavender",
                    "price": 2100,
                },
                {
                    "id": "T-4",
                    "seller": "S4",
                    "brand": "Auralis",
                    "category": "Audio",
                    "title": "Auralis Buds 3 Lite Wireless Earbuds",
                    "details": "Lavender",
                    "price": 1800,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 4)

    def test_different_ram_and_storage_do_not_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Zentro",
                    "category": "Mobiles",
                    "title": "Zentro Z5 Smartphone (6GB/128GB, Graphite)",
                    "details": "",
                    "price": 17000,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Zentro",
                    "category": "Mobiles",
                    "title": "Zentro Z5 Smartphone (8GB/256GB, Graphite)",
                    "details": "",
                    "price": 20000,
                },
                {
                    "id": "T-3",
                    "seller": "S3",
                    "brand": "Zentro",
                    "category": "Mobiles",
                    "title": "Zentro Z5 Smartphone (8GB/128GB, Graphite)",
                    "details": "",
                    "price": 18500,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 3)

    def test_different_shoe_sizes_and_wattage_do_not_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Trekline",
                    "category": "Footwear",
                    "title": "Trekline Runner 4 Running Shoes for Men (Grey, Size UK 9)",
                    "details": "",
                    "price": 2500,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Trekline",
                    "category": "Footwear",
                    "title": "Trekline Runner 4 Running Shoes for Men (Grey, Size UK 10)",
                    "details": "",
                    "price": 2500,
                },
                {
                    "id": "T-3",
                    "seller": "S3",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "Lumio SmartBulb WiFi LED Bulb (9 Watt)",
                    "details": "",
                    "price": 1400,
                },
                {
                    "id": "T-4",
                    "seller": "S4",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "Lumio SmartBulb WiFi LED Bulb (12W)",
                    "details": "",
                    "price": 1550,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 4)

    def test_single_versus_multipack_do_not_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Hydra",
                    "category": "Home",
                    "title": "Hydra Steel 750ml Insulated Water Bottle (Silver)",
                    "details": "",
                    "price": 850,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Hydra",
                    "category": "Home",
                    "title": "Pack of 2 - Hydra Steel 750ml Insulated Water Bottle (Silver)",
                    "details": "",
                    "price": 1650,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 2)

    def test_renewed_versus_unspecified_condition_do_not_merge(self) -> None:
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexa P8 5G Smartphone (8GB/256GB, Black)",
                    "details": "",
                    "price": 18500,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Nexa",
                    "category": "Mobiles",
                    "title": "Nexa P8 5G Smartphone (8GB/256GB, Black) Certified Renewed",
                    "details": "",
                    "price": 12900,
                },
            ]
        )
        self.assertEqual(grouped["group_id"].nunique(), 2)

    def test_prevents_transitive_false_merges(self) -> None:
        # Listing A omits colour, B states Black, C states Silver.
        # A may merge with B or C, but B and C must never end up in the same group.
        grouped = _run_pipeline_on_rows(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "Clickr M300 Wireless Mouse",
                    "details": "",
                    "price": 1400,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "Clickr M300 Wireless Mouse (Black)",
                    "details": "",
                    "price": 1420,
                },
                {
                    "id": "T-3",
                    "seller": "S3",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "Clickr M300 Wireless Mouse (Silver)",
                    "details": "",
                    "price": 1430,
                },
            ]
        )
        id_to_group = dict(zip(grouped["id"], grouped["group_id"]))
        self.assertNotEqual(id_to_group["T-2"], id_to_group["T-3"])
        self.assertEqual(grouped["group_id"].nunique(), 2)

    def test_output_generation_and_validation(self) -> None:
        raw_df = pd.DataFrame(
            [
                {
                    "id": "T-1",
                    "seller": "S1",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "Lumio SmartBulb WiFi LED Bulb (12 Watt)",
                    "details": "",
                    "price": 1500,
                },
                {
                    "id": "T-2",
                    "seller": "S2",
                    "brand": "Lumio",
                    "category": "Electronics",
                    "title": "SmartBulb 12W WiFi LED Bulb",
                    "details": "",
                    "price": 1450,
                },
            ]
        )
        featured = extract_features_dataframe(preprocess_listings(raw_df))
        grouped, summary = group_listings(featured)
        with tempfile.TemporaryDirectory() as tmp_dir:
            groups_path, summary_path, _ = write_outputs(
                grouped_df=grouped,
                summary=summary,
                execution_time_seconds=0.05,
                output_dir=Path(tmp_dir),
            )
            validate_outputs(
                raw_df=raw_df,
                grouped_df=grouped,
                summary=summary,
                groups_path=groups_path,
                summary_path=summary_path,
            )


if __name__ == "__main__":
    unittest.main()
