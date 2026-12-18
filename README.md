# Duplicate Listing Finder

An end-to-end entity resolution pipeline that groups marketplace product listings referring to the same physical product into deterministic product clusters while preventing false merges across variants, specifications, pack quantities, and conditions.

## Problem Statement

On an online marketplace, multiple sellers list the same product with noisy, reordered titles, spelling mistakes, promotional boilerplate, and specifications split inconsistently between `title` and `details`. At the same time, listings that look textually similar (such as base vs. `Pro`/`Lite`/`Max` variants, different RAM/storage tiers, shoe sizes, wattages, pack quantities, or renewed vs. new items) represent distinct products. Grouping two different products together is as harmful as missing a duplicate.

The pipeline processes the 500 input listings, groups identical products under shared `group_id` values (assigning singletons their own `group_id`), writes `output/groups.csv` and `output/summary.json`, and reports summary counts and heuristic confidence statistics.

## Dataset Description

Input files live in `data/`:
- `data/listings.csv`: 500 UTF-8 CSV product listings across 9 categories (`Audio`, `Bags`, `Electronics`, `Footwear`, `Home`, `Kitchen`, `Mobile Accessories`, `Mobiles`, `Wearables`) and 13 brands.
- `data/README.txt`: Column and output specification (`id`, `seller`, `brand`, `category`, `title`, `details`, `price`; `details` is missing in 377 of 500 rows).
- `data/ml-2-duplicate-listing-finder.pdf`: Assessment problem statement and deliverables.

## Technology Stack

- **Language**: Python (`3.14.6`)
- **Data Processing**: `pandas` (`3.1.2`)
- **Vectorization & Similarity**: `scikit-learn` (`1.10.0`) TF-IDF & cosine similarity, `RapidFuzz` (`4.0.1`) token sorting/set matching
- **Testing**: Standard library `unittest`
- **Frontend (Optional Explorer)**: React (`19.0.0`), Vite (`6.4.6`), plain CSS

## Modular Architecture

```text
├── main.py                  # Pipeline entrypoint, timing, summary display
├── requirements.txt         # Pinned dependencies
├── data/
│   ├── listings.csv
│   ├── README.txt
│   └── ml-2-duplicate-listing-finder.pdf
├── src/
│   ├── __init__.py
│   ├── preprocessing.py     # Missing-value handling, lowercasing, unit/punctuation normalization, promo removal
│   ├── features.py          # Regex/token spec extraction & explicit conflict detection
│   ├── matching.py          # Brand/category blocking, TF-IDF + RapidFuzz + spec scoring, compatibility gate
│   ├── grouping.py          # All-member compatible clustering, deterministic IDs, heuristic confidence
│   └── reporting.py         # CSV/JSON output generation & integrity validation
├── tests/
│   └── test_matching.py     # Unit tests for matching, conflict rejection, and output validation
├── output/
│   ├── groups.csv           # Required id,group_id mapping for all 500 listings
│   └── summary.json         # Grouping metrics, confidence distribution, and runtime
└── frontend/                # Lightweight React + Vite explorer reading Python-generated JSON
    ├── public/data/         # Exported dashboard.json and groups.csv
    └── src/                 # App, SummaryCards, FilterBar, GroupCard, and styles.css
```

## Matching & Grouping Algorithm

1. **Text Normalization (`src/preprocessing.py`)**: Handles missing values safely, lowercases text, strips promotional boilerplate (`100% genuine`, `original`, `sealed pack`, `asli product`, `best price`, `bill + warranty`, `1 year warranty`, `fast delivery`, `latest 2026 model`), standardizes units (`12 Watt` → `12w`, `10000 mAh` → `10000mah`, `750 ml` → `750ml`, `1.8 L` → `1.8l`), and normalizes punctuation while preserving decimal values and specs.
2. **Feature Extraction (`src/features.py`)**: Extracts `model`, `model_number`, `variant` (`pro`, `plus`, `max`, `lite`, `ultra`, `mini`), `ram`, `storage`, `size`, `capacity`, `wattage`, `quantity`, `colour`, and `condition` from normalized `title` and `details`, representing missing values as `"unknown"`.
3. **Candidate Blocking & Compatibility Filtering (`src/matching.py`)**:
   - Compares listings strictly within the same normalized `(brand, category)`.
   - Rejects pairs with explicit spec conflicts (`detect_specification_conflicts`), disjoint model identities, or asymmetric default-state qualifiers (`variant` missing vs `pro`/`lite`/`max`; `quantity` single vs `pack of 2`; `condition` unspecified vs `renewed`/`used`).
4. **Hybrid Similarity Scoring (`src/matching.py`)**:
   - Computes word-level (`1–2` n-gram) and character-level (`char_wb`, `3–5` n-gram) TF-IDF cosine similarities over `title_normalized` blended with RapidFuzz `token_sort_ratio` and `token_set_ratio`.
   - Combines `text_sim`, `model_sim`, and `spec_sim` into a `[0, 1]` score. Missing specifications never receive equality credit.
5. **Transitive-Safe Grouping (`src/grouping.py`)**:
   - Processes eligible pairs (`score >= 0.62`) in descending score order.
   - Before merging two groups, verifies compatibility and minimum pairwise linkage across **every cross-group member pair**, preventing transitive false merges through listings with missing fields.
   - Assigns deterministic `group_id` values (`G-001`..`G-164`) ordered by minimum listing `id`.

## Setup & Execution

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Execute the full pipeline and generate output/groups.csv, output/summary.json,
#    and frontend/public/data/dashboard.json
python main.py
```

### Frontend Dashboard (`frontend/`)

Make sure `python main.py` has been run first so `frontend/public/data/dashboard.json` and `frontend/public/data/groups.csv` are populated.

```powershell
cd frontend

# 1. Install frontend dependencies
npm install

# 2. Start the development server (http://localhost:5173/)
npm run dev

# 3. Build production bundle (outputs to frontend/dist/)
npm run build
```

The dashboard displays summary metric cards, searchable/filterable product groups (by brand, category, and duplicate-only toggle), expandable seller price comparison tables, heuristic confidence indicators (labeled as heuristic scores, not verified accuracy), and a `Download groups.csv` button.

## Results & Verification

### Pipeline Output (`python main.py`)
- **Total listings**: `500`
- **Distinct products**: `164`
- **Duplicate groups** (size > 1): `126`
- **Singleton groups** (size = 1): `38`
- **Execution time**: `0.1656s`
- **Generated files**: `output/groups.csv` (500 rows, exact columns `id,group_id`), `output/summary.json` (validated for 1-to-1 ID coverage and count consistency)
- **Heuristic group confidence** (`mean=0.9074`, `min=0.6947`, `max=1.0000`):
  - `< 0.50`: `0`
  - `0.50 – 0.69`: `1`
  - `0.70 – 0.84`: `38`
  - `0.85 – 1.00`: `125`

> **Confidence vs. Verified Accuracy**: Group confidence is a **heuristic score** computed from within-group pairwise matching scores (for duplicate groups) or separation from the nearest compatible neighbor (for singletons). Because `listings.csv` includes no ground-truth cluster labels, these scores indicate internal consistency rather than verified precision/recall.

### Unit Tests (`python -m unittest discover -s tests -v`)
- **9/9 tests passed** (`0.150s`), validating:
  - Reordered titles and spelling typos merge (`Nexaa`/`Smartphoen`)
  - Distinct model numbers (`P7` vs `P8`) stay separate
  - Base vs `Pro`/`Lite` variants stay separate
  - Different RAM/storage (`6GB/128GB` vs `8GB/256GB` vs `8GB/128GB`) stay separate
  - Different shoe sizes (`UK 9` vs `UK 10`) and wattages (`9W` vs `12W`) stay separate
  - Single-unit vs `Pack of 2` listings stay separate
  - `Certified Renewed` vs unspecified condition stay separate
  - Transitive false merges across missing-colour bridges are blocked
  - Output CSV/JSON schema and consistency validation passes

## Assumptions & Limitations

- **Colour & Condition Policy**: Unspecified in `data/README.txt` and the problem statement. This implementation treats explicit colour mismatches as separate products (aligning close shade names such as `midnight black`/`matte black` → `black`, `ocean blue`/`sky blue`/`light blue` → `blue`, `mint green` → `green`, and `rose gold` → `pink gold`). Unstated condition is kept as `"unknown"`, while explicit `"renewed"`/`"refurbished"` listings are prevented from merging with unspecified listings due to substantial price and SKU differences.
- **Same-Brand/Category Blocking**: Assumes sellers populate `brand` and `category` accurately in structured columns; cross-brand or miscategorized duplicates would not be paired without relaxed blocking.
- **Rule-Based Extraction**: Regex/token extractors handle the current electronics, fashion, home, and kitchen attribute formats cleanly, but expanding to new verticals (e.g., books/ISBNs or apparel sizing matrices) would require extending feature patterns.

## Design Note: Scaling to 20M Listings & 100k Daily Additions

1. **Multi-Key Candidate Indexing & ANN Blocking**: Replace full within-block $O(n^2)$ pairwise scoring with composite blocking keys `(category, normalized_brand, model_key)` backed by an inverted token index and approximate nearest-neighbor (ANN) search (e.g., FAISS/HNSW over quantized TF-IDF or embedding vectors) or MinHash LSH so each listing only evaluates a bounded top-$K$ candidate set.
2. **Incremental Daily Matching**: Maintain canonical product clusters in a persistent store; route the 100,000 daily incoming listings through normalization and feature extraction in streaming/micro-batches, matching them against existing cluster representations rather than re-clustering all 20 million listings.
3. **Compact Cluster Signatures for O(1) Compatibility**: Store each cluster's canonical spec signature (merged known `model_number`, `variant`, `ram`, `storage`, `size`, `capacity`, `wattage`, `quantity`, `colour`, `condition`) and medoid/centroid text representation so incoming listings validate all-member compatibility in constant time without scanning every historical member listing.
4. **Two-Stage Retrieval & Re-Ranking**: Run fast lexical/ANN candidate generation plus hard spec-conflict pruning in Stage 1, and apply richer pairwise scoring (RapidFuzz + spec weighting or a distilled cross-encoder) only to the surviving small candidate shortlist in Stage 2.
5. **Distributed Parallel Processing**: Shard the catalog and daily ingestion pipelines horizontally by `(category, brand_hash)` across stateless worker pools (e.g., Spark, Ray, or Kafka-backed workers), keeping shared cluster state partitioned so cross-shard lock contention is avoided.
6. **Quality Monitoring & Feedback Loop**: Track daily operational signals—singleton rate, cluster size spikes, intra-cluster price coefficient of variation, and borderline-confidence merges (`0.55–0.70`)—routing low-confidence pairs to human review and continuously evaluating pipeline updates against a curated golden labeled benchmark set.
