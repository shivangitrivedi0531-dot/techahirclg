"""Text preprocessing and normalization utilities for product listings."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

# Canonical unit mapping used to unify measurement representations while
# preserving the underlying numeric specifications.
_UNIT_MAP: dict[str, str] = {
    "tb": "tb",
    "terabyte": "tb",
    "terabytes": "tb",
    "gb": "gb",
    "gigabyte": "gb",
    "gigabytes": "gb",
    "mb": "mb",
    "megabyte": "mb",
    "megabytes": "mb",
    "kb": "kb",
    "kilobyte": "kb",
    "kilobytes": "kb",
    "mah": "mah",
    "w": "w",
    "watt": "w",
    "watts": "w",
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "g": "g",
    "gm": "g",
    "gms": "g",
    "gram": "g",
    "grams": "g",
    "ml": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "l": "l",
    "ltr": "l",
    "ltrs": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "inch": "inch",
    "inches": "inch",
}

_UNIT_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*("
    + "|".join(sorted(_UNIT_MAP, key=len, reverse=True))
    + r")\b"
)

# Promotional phrases stripped before matching so seller boilerplate does not
# obscure product identity or create false similarity between unrelated items.
_PROMO_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"\b100\s*%\s*(?:genuine|original)\b",
        r"\bgenuine\s+product\b",
        r"\basli\s+product\b",
        r"\bsealed\s+pack\b",
        r"\bsealed\b",
        r"\boriginal\b",
        r"\bbest\s+price\b",
        r"\bbill\s*(?:\+|&|and)\s*warranty\b",
        r"\bwith\s+\d+\s+years?\s+warranty\b",
        r"\b\d+\s+years?\s+warranty\b",
        r"\bfast\s+delivery\b",
        r"\bfree\s+(?:delivery|shipping)\b",
        r"\blatest\s+(?:\d{4}\s+)?model\b",
        r"\bbrand\s+new\b",
        r"\b(?:hot\s+deal|special\s+offer|limited\s+offer|offer\s+price)\b",
    )
)

# Replace punctuation/symbols with spaces while preserving decimal points
# inside numbers (e.g. 1.2l, 1.8l).
_NON_DECIMAL_PUNCT_PATTERN = re.compile(r"(?<!\d)\.|\.(?!\d)|[^\w\s.]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_missing_text(value: Any) -> str:
    """Return a stripped string for non-null values, or an empty string."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_units(text: str) -> str:
    """Normalize unit expressions (e.g. '12 watt' -> '12w', '10000 mah' -> '10000mah')."""
    return _UNIT_PATTERN.sub(
        lambda match: f"{match.group(1)}{_UNIT_MAP[match.group(2)]}",
        text,
    )


def remove_promotional_phrases(text: str) -> str:
    """Remove boilerplate promotional wording without altering product specs."""
    cleaned = text
    for pattern in _PROMO_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def normalize_text(value: Any) -> str:
    """Normalize listing text (title or details) while preserving product specs."""
    text = clean_missing_text(value)
    if not text:
        return ""

    text = text.lower()
    text = remove_promotional_phrases(text)
    text = normalize_units(text)
    text = _NON_DECIMAL_PUNCT_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def preprocess_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the listings DataFrame with normalized text columns."""
    processed = df.copy()

    for col in ("brand", "category", "title", "details"):
        if col in processed.columns:
            processed[col] = processed[col].fillna("")

    processed["title_normalized"] = processed["title"].map(normalize_text)
    processed["details_normalized"] = processed["details"].map(normalize_text)
    processed["brand_normalized"] = processed["brand"].map(normalize_text)
    processed["category_normalized"] = processed["category"].map(normalize_text)
    processed["combined_text"] = (
        processed["title_normalized"] + " " + processed["details_normalized"]
    ).str.strip()

    return processed
