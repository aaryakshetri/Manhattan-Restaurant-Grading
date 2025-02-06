"""
data_pipeline.py
────────────────
Loads, cleans, and feature-engineers the DOHMH Manhattan 2024
restaurant inspection dataset from the NYC Open Data Socrata API.
"""

import requests
import pandas as pd
import numpy as np
from io import StringIO
import logging
import os
import time

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
DATASET_ID  = "43nn-pn8j"
BASE_URL    = f"https://data.cityofnewyork.us/resource/{DATASET_ID}.csv"
APP_TOKEN   = os.getenv("NYC_APP_TOKEN", "")          # optional but removes rate-limit
CACHE_PATH  = "manhattan_2024_raw.csv"
OUTPUT_PATH = "manhattan_2024_features.csv"

# Keep all Cycle Inspections (Initial + Re-Inspection).
# B and C grades almost exclusively come from re-inspections — NYC only assigns
# those grades after a restaurant fails the initial and gets re-inspected.
# Filtering to Initial only gives ~100% Grade A and kills model training.
VALID_INSPECTION_TYPES_PATTERN = r"Cycle Inspection"

# Grades we actually want to model (drop pending / not-yet-graded)
VALID_GRADES = {"A", "B", "C"}

# ─── 1. Fetch ──────────────────────────────────────────────────────────────────
def fetch_raw(use_cache: bool = True) -> pd.DataFrame:
    """
    Pull Manhattan 2024 rows from the Socrata API with pagination.
    Writes a raw CSV cache so subsequent runs are instant.
    """
    if use_cache and os.path.exists(CACHE_PATH):
        log.info(f"Loading raw data from cache: {CACHE_PATH}")
        return pd.read_csv(CACHE_PATH, dtype=str, low_memory=False)

    log.info("Fetching from NYC Open Data …")
    all_frames = []
    limit   = 50_000
    offset  = 0
    headers = {"X-App-Token": APP_TOKEN} if APP_TOKEN else {}

    where_clause = (
        "boro = 'Manhattan' "
        "AND inspection_date >= '2024-01-01T00:00:00' "
        "AND inspection_date <  '2025-01-01T00:00:00'"
    )

    while True:
        params = {
            "$where":  where_clause,
            "$limit":  limit,
            "$offset": offset,
            "$order":  "inspection_date ASC",
        }
        resp = requests.get(BASE_URL, params=params, headers=headers, timeout=60)
        resp.raise_for_status()

        chunk = pd.read_csv(StringIO(resp.text), dtype=str, low_memory=False)
        if chunk.empty:
            break

        all_frames.append(chunk)
        log.info(f"  fetched rows {offset} – {offset + len(chunk)}")
        offset += limit

        if len(chunk) < limit:
            break
        time.sleep(0.3)   # be polite to the API

    df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    log.info(f"Total raw rows fetched: {len(df):,}")

    df.to_csv(CACHE_PATH, index=False)
    log.info(f"Raw data cached to {CACHE_PATH}")
    return df


# ─── 2. Clean ──────────────────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise column names, fix types, and drop junk rows.
    """
    # Normalise column names
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[\s/]+", "_", regex=True)
    )

    # ── Type coercions ────────────────────────────────────────────────────────
    df["inspection_date"] = pd.to_datetime(df["inspection_date"], errors="coerce")
    df["grade_date"]      = pd.to_datetime(df["grade_date"],      errors="coerce")
    df["score"]           = pd.to_numeric(df["score"], errors="coerce")

    # ── Drop placeholder / not-yet-inspected rows ─────────────────────────────
    # inspection_date == 1900-01-01 means "not yet inspected"
    df = df[df["inspection_date"].dt.year != 1900]

    # ── Strip whitespace from text columns ────────────────────────────────────
    for col in ["grade", "cuisine_description", "inspection_type",
                "critical_flag", "action", "violation_code"]:
        if col in df.columns:
            df[col] = df[col].str.strip()

    # ── Standardise BORO capitalisation ───────────────────────────────────────
    if "boro" in df.columns:
        df["boro"] = df["boro"].str.title()

    # ── Keep only Cycle Inspections (Initial + Re-Inspection) ────────────────
    if "inspection_type" in df.columns:
        mask = df["inspection_type"].str.contains(
            VALID_INSPECTION_TYPES_PATTERN, case=False, na=False, regex=True
        )
        df = df[mask]
        log.info(f"After inspection_type filter: {len(df):,} rows")
        log.info(f"Inspection types kept:\n{df['inspection_type'].value_counts().to_string()}")

    # ── Drop rows with no grade or an unmodellable grade ─────────────────────
    df = df[df["grade"].isin(VALID_GRADES)]
    log.info(f"After grade filter (A/B/C only): {len(df):,} rows")

    return df.reset_index(drop=True)


# ─── 3. Aggregate to inspection level ─────────────────────────────────────────
def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Raw data has one row per violation.  Collapse to one row per inspection.
    """
    def safe_list(x):
        return list(x.dropna().unique())

    agg = (
        df.groupby(["camis", "inspection_date"], as_index=False)
          .agg(
              dba             = ("dba",                  "first"),
              boro            = ("boro",                 "first"),
              zipcode         = ("zipcode",              "first"),
              cuisine         = ("cuisine_description",  "first"),
              score           = ("score",                "first"),
              grade           = ("grade",                "first"),
              grade_date      = ("grade_date",           "first"),
              action          = ("action",               "first"),
              num_violations  = ("violation_code",       "count"),
              num_critical    = ("critical_flag",
                                 lambda x: (x.str.strip() == "Critical").sum()),
              num_not_critical= ("critical_flag",
                                 lambda x: (x.str.strip() == "Not Critical").sum()),
              violation_codes = ("violation_code",       safe_list),
          )
    )

    log.info(f"After aggregation: {len(agg):,} inspections")
    return agg


# ─── 4. Feature engineering ───────────────────────────────────────────────────
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ML-ready features from the aggregated inspection DataFrame.
    """
    out = df.copy()

    # ── Is this a re-inspection? (strong predictor — B/C mostly from these) ──
    out["is_reinspection"] = out["inspection_date"].apply(lambda _: 0)  # placeholder
    if "action" in out.columns:
        out["is_reinspection"] = out["action"].str.contains(
            "re-?inspection|re-?opened|re-?closed", case=False, na=False
        ).astype(int)

    # ── Datetime features ─────────────────────────────────────────────────────
    out["month"]       = out["inspection_date"].dt.month
    out["quarter"]     = out["inspection_date"].dt.quarter
    out["day_of_week"] = out["inspection_date"].dt.dayofweek   # 0 = Monday
    out["is_weekend"]  = (out["day_of_week"] >= 5).astype(int)

    # ── Score buckets ─────────────────────────────────────────────────────────
    # NYC grading: 0–13 = A, 14–27 = B, 28+ = C
    out["score_bucket"] = pd.cut(
        out["score"],
        bins=[-1, 13, 27, 200],
        labels=["low_0_13", "mid_14_27", "high_28plus"],
    )

    # ── Critical violation ratio ──────────────────────────────────────────────
    total = out["num_violations"].replace(0, np.nan)
    out["critical_ratio"] = out["num_critical"] / total
    out["critical_ratio"] = out["critical_ratio"].fillna(0).round(4)

    # ── Has any critical violation ─────────────────────────────────────────────
    out["has_critical"] = (out["num_critical"] > 0).astype(int)

    # ── Encode grade as ordinal target ────────────────────────────────────────
    out["grade_label"] = out["grade"].map({"A": 0, "B": 1, "C": 2})

    # ── Top-N cuisine encoding ─────────────────────────────────────────────────
    top_cuisines = (
        out["cuisine"].value_counts().head(20).index.tolist()
    )
    out["cuisine_clean"] = out["cuisine"].where(
        out["cuisine"].isin(top_cuisines), other="Other"
    )

    # ── Zipcode as categorical (top 30) ──────────────────────────────────────
    top_zips = out["zipcode"].value_counts().head(30).index.tolist()
    out["zipcode_clean"] = out["zipcode"].where(
        out["zipcode"].isin(top_zips), other="Other"
    )

    # ── One-hot encode cuisine and zipcode ────────────────────────────────────
    # prefix "cui_" (not "cuisine_") avoids collision with the "cuisine_clean"
    # string column when build_feature_matrix filters by startswith().
    # Cast to int so 0/1 values survive a CSV round-trip (no True/False strings).
    cuisine_dummies = pd.get_dummies(
        out["cuisine_clean"], prefix="cui", drop_first=False
    ).astype(int)
    zip_dummies = pd.get_dummies(
        out["zipcode_clean"], prefix="zip", drop_first=False
    ).astype(int)
    out = pd.concat([out, cuisine_dummies, zip_dummies], axis=1)

    log.info(f"Feature matrix shape: {out.shape}")
    return out


# ─── 5. Build ML feature matrix ───────────────────────────────────────────────
def build_feature_matrix(df: pd.DataFrame):
    """
    Return (X, y) ready for sklearn, plus the full enriched DataFrame.
    """
    # NOTE: 'score' is intentionally excluded from features.
    # Grade is deterministically derived from score (0-13=A, 14-27=B, 28+=C),
    # so including it causes 100% accuracy via leakage — the model just learns
    # a threshold rule, not anything generalisable.
    # The meaningful ML question is: given violations, cuisine, and location,
    # can we predict grade WITHOUT already knowing the score?
    numeric_base = [
        "num_violations", "num_critical",
        "num_not_critical", "critical_ratio", "has_critical",
        "is_reinspection",
        "month", "quarter", "day_of_week", "is_weekend",
    ]
    cuisine_cols = [c for c in df.columns if c.startswith("cui_")]
    zip_cols     = [c for c in df.columns if c.startswith("zip_")]

    feature_cols = numeric_base + cuisine_cols + zip_cols
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df["grade_label"].copy()

    # Fill any remaining NaNs in features
    X = X.fillna(X.median(numeric_only=True))

    # Drop rows where the label is missing, then cast to int.
    # grade_label can come back as float (0.0/1.0/2.0) after a CSV round-trip.
    valid = y.notna()
    X, y  = X[valid].reset_index(drop=True), y[valid].astype(int).reset_index(drop=True)
    df_valid = df[valid].reset_index(drop=True)

    grade_map = {0: "A", 1: "B", 2: "C"}
    dist = {grade_map[k]: int(v) for k, v in y.value_counts().sort_index().items()}
    log.info(f"Label distribution: {dist}")

    return X, y, df_valid


# ─── 6. Pipeline entry point ───────────────────────────────────────────────────
def run_pipeline(use_cache: bool = True) -> pd.DataFrame:
    """
    Full pipeline: fetch → clean → aggregate → engineer.
    Returns the feature-engineered DataFrame and saves it to OUTPUT_PATH.
    """
    raw  = fetch_raw(use_cache=use_cache)
    cln  = clean(raw)
    agg  = aggregate(cln)
    feat = engineer(agg)

    feat.to_csv(OUTPUT_PATH, index=False)
    log.info(f"Feature data saved to {OUTPUT_PATH}")
    return feat


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = run_pipeline(use_cache=True)
    print(df[["dba", "inspection_date", "grade", "score",
              "num_violations", "num_critical", "critical_ratio"]].head(10))
    print("\nGrade distribution:")
    print(df["grade"].value_counts())
    print("\nTop cuisines:")
    print(df["cuisine"].value_counts().head(10))
