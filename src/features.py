"""Lightweight regex and token-based product feature extraction.

Assumptions for specification conflict detection (unspecified in README.txt
and the problem statement):
1. Missing specifications are represented as ``UNKNOWN`` ("unknown") and are
   never treated as conflicts against known values.
2. Colour: Explicit colour mismatches between two listings are treated as
   conflicts because sellers list colour-specific SKUs for price comparison.
   Common shade qualifiers (e.g. "midnight black", "matte black" -> "black";
   "ocean blue", "sky blue", "light blue" -> "blue") are aligned to a base
   colour family so shade-wording variations do not trigger false conflicts.
3. Condition: Explicit condition markers ("certified renewed", "renewed",
   "refurbished" -> "renewed"; "brand new", "new" -> "new") are extracted.
   Listings without an explicit condition marker remain "unknown" rather than
   being assumed "new", consistent with the missing-as-unknown rule. Explicit
   mismatches (e.g. "new" vs. "renewed") are flagged as conflicts.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

import pandas as pd

UNKNOWN = "unknown"

FEATURE_COLUMNS: tuple[str, ...] = (
    "model",
    "model_number",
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

# Multi-word colours must precede single-word colours in regex alternation.
_MULTIWORD_COLOURS: tuple[str, ...] = (
    "midnight black",
    "matte black",
    "ocean blue",
    "sky blue",
    "light blue",
    "mint green",
    "pink gold",
    "rose gold",
)

_SINGLE_COLOURS: tuple[str, ...] = (
    "black",
    "white",
    "silver",
    "grey",
    "gray",
    "blue",
    "navy",
    "red",
    "green",
    "pink",
    "gold",
    "lavender",
    "graphite",
    "olive",
    "maroon",
    "teal",
    "indigo",
    "transparent",
    "beige",
    "brown",
    "yellow",
    "orange",
    "purple",
)

_COLOUR_PATTERN = re.compile(
    r"\b(" + "|".join(_MULTIWORD_COLOURS + _SINGLE_COLOURS) + r")\b"
)

BASE_COLOUR_MAP: dict[str, str] = {
    "midnight black": "black",
    "matte black": "black",
    "ocean blue": "blue",
    "sky blue": "blue",
    "light blue": "blue",
    "mint green": "green",
    "rose gold": "pink gold",
    "gray": "grey",
}

_CONDITION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:certified\s+renewed|renewed|refurbished)\b"), "renewed"),
    (re.compile(r"\b(?:open\s+box|pre\s*owned|second\s*hand|used)\b"), "used"),
    (re.compile(r"\b(?:brand\s+new|new)\b"), "new"),
)

_VARIANT_PATTERN = re.compile(r"\b(pro|plus|max|lite|ultra|mini)\b")

_EXPLICIT_RAM_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?(?:gb|mb))\s+ram\b")
_EXPLICIT_STORAGE_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?(?:gb|tb))\s+storage\b")
_MEMORY_TOKEN_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)(tb|gb|mb)\b")

_CAPACITY_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?(?:mah|ml|l))\b")
_WATTAGE_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?w)\b")
_QUANTITY_PATTERN = re.compile(
    r"\b(?:pack|combo(?:\s+set)?|set)\s+of\s+(\d+)\b|\b(\d+)\s*(?:pack|pcs|pieces)\b"
)

_SHOE_SIZE_PATTERN = re.compile(r"\b(?:size\s+)?((?:uk|us|eu)\s*\d+(?:\.\d+)?)\b")
_DIMENSION_SIZE_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?(?:mm|cm|inch))\b")
_BEDDING_SIZE_PATTERN = re.compile(r"\b(single|double|queen|king)\b")
_TV_SCREEN_SIZE_PATTERN = re.compile(r"\b(24|32|40|43|50|55|65|75)\b")

# Alphanumeric codes like p8, z5s, m300 (must start with a letter so 5g/8gb/12w are excluded).
_ALNUM_MODEL_PATTERN = re.compile(r"\b([a-z]{1,3}\d+[a-z]?)\b")
# Series + numeric model identifier like "note 11", "buds 4", "fit 3", "voyager 45".
# Negative lookahead (?!\.) prevents splitting decimal capacities like "1.8l" into "1".
_SERIES_MODEL_PATTERN = re.compile(r"\b([a-z]{3,})\s+(\d{1,4})\b(?!\.)")

_NON_MODEL_SERIES_WORDS: frozenset[str] = frozenset(
    {
        "size",
        "uk",
        "us",
        "eu",
        "pack",
        "set",
        "combo",
        "of",
        "with",
        "for",
        "year",
        "ram",
        "storage",
    }
)

_NON_MODEL_TRAILING_TOKENS: frozenset[str] = frozenset(
    {
        "jars",
        "jar",
        "pillow",
        "covers",
        "cover",
    }
)

_GENERIC_PRODUCT_WORDS: frozenset[str] = frozenset(
    {
        "smartphone",
        "smartphoen",
        "5g",
        "4g",
        "wireless",
        "bluetooth",
        "earbuds",
        "earbudss",
        "headphones",
        "mouse",
        "power",
        "bank",
        "wifi",
        "led",
        "bulb",
        "tv",
        "smartwatch",
        "fitness",
        "running",
        "shoes",
        "shoe",
        "for",
        "men",
        "women",
        "laptop",
        "backpack",
        "insulated",
        "water",
        "bottle",
        "botle",
        "with",
        "pillow",
        "covers",
        "bedsheet",
        "air",
        "fryer",
        "electric",
        "kettle",
        "mixer",
        "grinder",
        "jars",
        "induction",
        "cooktop",
        "silicone",
        "case",
        "compatible",
        "transparent",
        "shockproof",
        "cover",
        "ram",
        "storage",
        "size",
        "uk",
        "us",
        "eu",
        "pack",
        "combo",
        "set",
        "of",
    }
)


def _extract_ram_and_storage(text: str) -> tuple[str, str]:
    """Extract RAM and storage specifications from normalized text."""
    ram_match = _EXPLICIT_RAM_PATTERN.search(text)
    storage_match = _EXPLICIT_STORAGE_PATTERN.search(text)

    ram = ram_match.group(1) if ram_match else UNKNOWN
    storage = storage_match.group(1) if storage_match else UNKNOWN

    if ram != UNKNOWN and storage != UNKNOWN:
        return ram, storage

    tokens = [
        (float(num), unit, f"{num}{unit}")
        for num, unit in _MEMORY_TOKEN_PATTERN.findall(text)
    ]
    if not tokens:
        return ram, storage

    if len(tokens) >= 2:
        # Sort by size in MB-equivalent so RAM precedes storage even if order varies.
        def _to_mb(num: float, unit: str) -> float:
            if unit == "tb":
                return num * 1024 * 1024
            if unit == "gb":
                return num * 1024
            return num

        ordered = sorted(tokens, key=lambda item: _to_mb(item[0], item[1]))
        if ram == UNKNOWN:
            ram = ordered[0][2]
        if storage == UNKNOWN:
            storage = ordered[-1][2]
        return ram, storage

    num, unit, raw = tokens[0]
    if unit == "tb" or (unit == "gb" and num >= 32):
        if storage == UNKNOWN:
            storage = raw
    elif ram == UNKNOWN:
        ram = raw
    return ram, storage


def _extract_size(text: str) -> str:
    """Extract size specification (shoe, dial/dimension, bedding, or TV screen)."""
    shoe_match = _SHOE_SIZE_PATTERN.search(text)
    if shoe_match:
        return re.sub(r"\s+", " ", shoe_match.group(1)).strip()

    dim_match = _DIMENSION_SIZE_PATTERN.search(text)
    if dim_match:
        return dim_match.group(1)

    bedding_match = _BEDDING_SIZE_PATTERN.search(text)
    if bedding_match:
        return bedding_match.group(1)

    if "tv" in text.split():
        tv_match = _TV_SCREEN_SIZE_PATTERN.search(text)
        if tv_match:
            return f"{tv_match.group(1)}inch"

    return UNKNOWN


def _extract_capacity(text: str) -> str:
    """Extract capacity (mAh, ml, l) from normalized text."""
    match = _CAPACITY_PATTERN.search(text)
    return match.group(1) if match else UNKNOWN


def _extract_wattage(text: str) -> str:
    """Extract wattage (e.g. 12w, 750w) from normalized text."""
    match = _WATTAGE_PATTERN.search(text)
    return match.group(1) if match else UNKNOWN


def _extract_quantity(text: str) -> str:
    """Extract pack/bundle quantity when explicitly specified."""
    match = _QUANTITY_PATTERN.search(text)
    if not match:
        return UNKNOWN
    return match.group(1) or match.group(2) or UNKNOWN


def _extract_colour(text: str) -> str:
    """Extract the most specific colour phrase from normalized text."""
    match = _COLOUR_PATTERN.search(text)
    return match.group(1) if match else UNKNOWN


def _extract_condition(text: str) -> str:
    """Extract explicit product condition, returning 'unknown' if unstated."""
    for pattern, label in _CONDITION_PATTERNS:
        if pattern.search(text):
            return label
    return UNKNOWN


def _extract_variant(text: str) -> str:
    """Extract product tier variant(s) such as pro, plus, max, or lite."""
    matches = _VARIANT_PATTERN.findall(text)
    if not matches:
        return UNKNOWN
    # Preserve order while deduplicating.
    return " ".join(dict.fromkeys(matches))


def _extract_model_number(text: str) -> str:
    """Extract alphanumeric or series-numeric model identifier."""
    alnum_matches = _ALNUM_MODEL_PATTERN.findall(text)
    if alnum_matches:
        return " ".join(dict.fromkeys(alnum_matches))

    tokens = text.split()
    for match in _SERIES_MODEL_PATTERN.finditer(text):
        series_word, number = match.group(1), match.group(2)
        if series_word in _NON_MODEL_SERIES_WORDS:
            continue
        # Skip trailing count nouns such as "3 jars" or "2 pillow covers".
        after = text[match.end() :].strip().split()
        if after and after[0] in _NON_MODEL_TRAILING_TOKENS:
            continue
        # Skip "band" when it is simply preceded by a brand/model without being a model? No, "band 5" IS the model!
        if f"{series_word} {number}" in " ".join(tokens):
            return f"{series_word} {number}"

    return UNKNOWN


def _extract_model_name(
    title_norm: str,
    brand_norm: str,
    extracted: dict[str, str],
) -> str:
    """Derive a clean model name from normalized title after stripping specs."""
    cleaned = title_norm

    # Strip explicit spec spans before token filtering.
    for pattern in (
        _COLOUR_PATTERN,
        _QUANTITY_PATTERN,
        _SHOE_SIZE_PATTERN,
        _DIMENSION_SIZE_PATTERN,
        _BEDDING_SIZE_PATTERN,
        _CAPACITY_PATTERN,
        _WATTAGE_PATTERN,
        _EXPLICIT_RAM_PATTERN,
        _EXPLICIT_STORAGE_PATTERN,
        _MEMORY_TOKEN_PATTERN,
        _VARIANT_PATTERN,
    ):
        cleaned = pattern.sub(" ", cleaned)

    for pattern, _ in _CONDITION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)

    # Remove leading/duplicate brand tokens including trailing-'a' typos (e.g. nexaa).
    brand_variants = {brand_norm, f"{brand_norm}a"} if brand_norm else set()
    tokens = cleaned.split()

    # Keep "band" when part of a numeric model like "band 5", otherwise strip generic type nouns.
    kept_tokens: list[str] = []
    for idx, token in enumerate(tokens):
        if token in brand_variants:
            continue
        if token in _GENERIC_PRODUCT_WORDS:
            continue
        # Drop standalone count numbers tied to "jars" or "pillow covers".
        next_token = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if token.isdigit() and next_token in _NON_MODEL_TRAILING_TOKENS:
            continue
        if token == "band" and not next_token.isdigit():
            continue
        kept_tokens.append(token)

    model = " ".join(kept_tokens).strip()
    return model if model else UNKNOWN


def extract_listing_features(
    title_normalized: str,
    details_normalized: str = "",
    brand_normalized: str = "",
) -> dict[str, str]:
    """Extract structured product specifications from normalized listing text."""
    combined = f"{title_normalized} {details_normalized}".strip()

    ram, storage = _extract_ram_and_storage(combined)
    variant = _extract_variant(combined)
    size = _extract_size(combined)
    capacity = _extract_capacity(combined)
    wattage = _extract_wattage(combined)
    quantity = _extract_quantity(combined)
    colour = _extract_colour(combined)
    condition = _extract_condition(combined)
    model_number = _extract_model_number(title_normalized or combined)

    features: dict[str, str] = {
        "model": UNKNOWN,
        "model_number": model_number,
        "variant": variant,
        "ram": ram,
        "storage": storage,
        "size": size,
        "capacity": capacity,
        "wattage": wattage,
        "quantity": quantity,
        "colour": colour,
        "condition": condition,
    }
    features["model"] = _extract_model_name(title_normalized, brand_normalized, features)
    return features


def normalize_colour_for_conflict(colour: str) -> str:
    """Map colour shade variants to base colour family for conflict checks."""
    return BASE_COLOUR_MAP.get(colour, colour)


def detect_specification_conflicts(
    features_a: Mapping[str, Any],
    features_b: Mapping[str, Any],
) -> dict[str, tuple[str, str]]:
    """Detect explicit specification conflicts between two feature dictionaries.

    Missing values (``"unknown"``, ``None``, or empty strings) are never treated
    as conflicts. Returns a mapping of conflicting field -> ``(val_a, val_b)``.
    """
    conflicts: dict[str, tuple[str, str]] = {}
    spec_fields = (
        "model_number",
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

    for field in spec_fields:
        val_a = str(features_a.get(field) or UNKNOWN).strip() or UNKNOWN
        val_b = str(features_b.get(field) or UNKNOWN).strip() or UNKNOWN

        if val_a == UNKNOWN or val_b == UNKNOWN:
            continue

        cmp_a = (
            normalize_colour_for_conflict(val_a) if field == "colour" else val_a
        )
        cmp_b = (
            normalize_colour_for_conflict(val_b) if field == "colour" else val_b
        )

        if cmp_a != cmp_b:
            conflicts[field] = (val_a, val_b)

    return conflicts


def extract_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add extracted specification columns to a preprocessed listings DataFrame."""
    result = df.copy()
    records = [
        extract_listing_features(
            title_normalized=row.title_normalized,
            details_normalized=row.details_normalized,
            brand_normalized=row.brand_normalized,
        )
        for row in result.itertuples(index=False)
    ]
    features_df = pd.DataFrame(records, index=result.index)
    for col in FEATURE_COLUMNS:
        result[col] = features_df[col]
    return result
