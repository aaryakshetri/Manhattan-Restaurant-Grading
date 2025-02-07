"""
api.py
──────
FastAPI backend exposing the Manhattan 2024 restaurant inspection data.

Endpoints
─────────
GET  /health              — liveness check
POST /data/load           — (re)load & process data
GET  /data/summary        — top-level KPIs
GET  /data/grades         — grade distribution
GET  /data/scores         — score distribution histogram
GET  /data/violations     — violation frequency table
GET  /data/cuisine        — grade breakdown by cuisine
GET  /data/trends         — monthly inspection trend
GET  /data/inspections    — paginated full inspection list
POST /model/train         — train a simple gradient-boosted classifier
POST /model/predict       — predict grade for a new inspection
"""

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime

log = logging.getLogger(__name__)

app = FastAPI(
    title="NYC Restaurant Inspection API",
    description="Manhattan 2024 DOHMH data — cleaned, engineered, and model-ready.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── In-memory state ──────────────────────────────────────────────────────────
STATE = {
    "df":      None,   # full feature DataFrame
    "X":       None,   # ML feature matrix
    "y":       None,   # ML labels
    "model":   None,   # trained classifier
    "loaded_at": None,
}

OUTPUT_PATH = "manhattan_2024_features.csv"


# ─── Helpers ──────────────────────────────────────────────────────────────────
def require_data():
    if STATE["df"] is None:
        raise HTTPException(
            status_code=503,
            detail="Data not loaded. Call POST /data/load first."
        )
    return STATE["df"]


def nan_safe(obj):
    """Recursively replace NaN/inf with None for JSON serialisation."""
    if isinstance(obj, dict):
        return {k: nan_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [nan_safe(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    return obj


# ─── /health ──────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Meta"])
def health():
    return {
        "status":    "ok",
        "data_loaded": STATE["df"] is not None,
        "loaded_at": STATE["loaded_at"],
        "rows":      len(STATE["df"]) if STATE["df"] is not None else 0,
    }


# ─── /data/load ───────────────────────────────────────────────────────────────
class LoadResponse(BaseModel):
    rows: int
    columns: int
    loaded_at: str
    grade_counts: dict

@app.post("/data/load", response_model=LoadResponse, tags=["Data"])
def load_data(refresh: bool = Query(False, description="Force re-fetch from API")):
    """
    Load (or reload) the dataset.
    - If `refresh=false` (default) and a local CSV exists, use that.
    - If `refresh=true`, fetch fresh from NYC Open Data.
    """
    from data_pipeline import run_pipeline, build_feature_matrix

    use_cache = not refresh
    df   = run_pipeline(use_cache=use_cache)
    X, y, df_valid = build_feature_matrix(df)

    STATE["df"]        = df_valid
    STATE["X"]         = X
    STATE["y"]         = y
    STATE["loaded_at"] = datetime.utcnow().isoformat()
    STATE["model"]     = None   # reset model on reload

    return LoadResponse(
        rows         = len(df_valid),
        columns      = len(df_valid.columns),
        loaded_at    = STATE["loaded_at"],
        grade_counts = df_valid["grade"].value_counts().to_dict(),
    )


# ─── /data/summary ────────────────────────────────────────────────────────────
@app.get("/data/summary", tags=["Data"])
def summary():
    df = require_data()
    score_stats = df["score"].describe()

    return nan_safe({
        "total_inspections":    int(len(df)),
        "unique_restaurants":   int(df["camis"].nunique()),
        "unique_cuisines":      int(df["cuisine"].nunique()),
        "grade_distribution":   df["grade"].value_counts().to_dict(),
        "pct_grade_a":          round(float((df["grade"] == "A").mean() * 100), 1),
        "avg_score":            round(float(df["score"].mean()), 2),
        "median_score":         round(float(df["score"].median()), 2),
        "avg_violations":       round(float(df["num_violations"].mean()), 2),
        "avg_critical":         round(float(df["num_critical"].mean()), 2),
        "pct_has_critical":     round(float(df["has_critical"].mean() * 100), 1),
        "score_stats": {
            "min":  nan_safe(score_stats["min"]),
            "p25":  nan_safe(score_stats["25%"]),
            "p50":  nan_safe(score_stats["50%"]),
            "p75":  nan_safe(score_stats["75%"]),
            "max":  nan_safe(score_stats["max"]),
        },
        "date_range": {
            "start": str(df["inspection_date"].min().date()),
            "end":   str(df["inspection_date"].max().date()),
        },
    })


# ─── /data/grades ─────────────────────────────────────────────────────────────
@app.get("/data/grades", tags=["Data"])
def grades():
    df = require_data()
    counts = df["grade"].value_counts().to_dict()
    total  = len(df)
    return {
        "labels":     list(counts.keys()),
        "counts":     list(counts.values()),
        "percentages": {g: round(n / total * 100, 1) for g, n in counts.items()},
    }


# ─── /data/scores ─────────────────────────────────────────────────────────────
@app.get("/data/scores", tags=["Data"])
def scores(bins: int = Query(30, ge=5, le=100)):
    df  = require_data()
    s   = df["score"].dropna()
    counts, edges = np.histogram(s, bins=bins)
    return {
        "bin_edges":  [round(float(e), 1) for e in edges],
        "counts":     [int(c) for c in counts],
        "by_grade": {
            grade: nan_safe(
                df[df["grade"] == grade]["score"]
                  .describe()[["mean", "50%", "std"]]
                  .rename({"50%": "median"})
                  .to_dict()
            )
            for grade in ["A", "B", "C"]
        },
    }


# ─── /data/violations ─────────────────────────────────────────────────────────
@app.get("/data/violations", tags=["Data"])
def violations(top_n: int = Query(15, ge=5, le=50)):
    df = require_data()

    # Explode violation_codes lists (stored as string repr in CSV)
    import ast
    def safe_parse(x):
        if isinstance(x, list):
            return x
        try:
            return ast.literal_eval(x)
        except Exception:
            return []

    codes = df["violation_codes"].apply(safe_parse).explode().dropna()
    freq  = codes.value_counts().head(top_n)

    return {
        "violation_codes": freq.index.tolist(),
        "counts":          freq.values.tolist(),
        "avg_violations_by_grade": nan_safe(
            df.groupby("grade")["num_violations"].mean().round(2).to_dict()
        ),
        "avg_critical_by_grade": nan_safe(
            df.groupby("grade")["num_critical"].mean().round(2).to_dict()
        ),
    }


# ─── /data/cuisine ────────────────────────────────────────────────────────────
@app.get("/data/cuisine", tags=["Data"])
def cuisine(top_n: int = Query(15, ge=5, le=40)):
    df   = require_data()
    top  = df["cuisine"].value_counts().head(top_n).index

    rows = []
    for c in top:
        sub = df[df["cuisine"] == c]
        rows.append({
            "cuisine":    c,
            "count":      int(len(sub)),
            "pct_A":      round(float((sub["grade"] == "A").mean() * 100), 1),
            "pct_B":      round(float((sub["grade"] == "B").mean() * 100), 1),
            "pct_C":      round(float((sub["grade"] == "C").mean() * 100), 1),
            "avg_score":  nan_safe(round(float(sub["score"].mean()), 2)),
            "avg_critical": nan_safe(round(float(sub["num_critical"].mean()), 2)),
        })
    return {"cuisines": rows}


# ─── /data/trends ─────────────────────────────────────────────────────────────
@app.get("/data/trends", tags=["Data"])
def trends():
    df   = require_data()
    df   = df.copy()
    df["month_str"] = df["inspection_date"].dt.to_period("M").astype(str)

    monthly = df.groupby("month_str").agg(
        total         = ("grade", "count"),
        grade_a       = ("grade", lambda x: (x == "A").sum()),
        grade_b       = ("grade", lambda x: (x == "B").sum()),
        grade_c       = ("grade", lambda x: (x == "C").sum()),
        avg_score     = ("score", "mean"),
        avg_violations= ("num_violations", "mean"),
    ).reset_index().sort_values("month_str")

    return nan_safe({
        "months":          monthly["month_str"].tolist(),
        "totals":          monthly["total"].tolist(),
        "grade_a":         monthly["grade_a"].tolist(),
        "grade_b":         monthly["grade_b"].tolist(),
        "grade_c":         monthly["grade_c"].tolist(),
        "avg_score":       monthly["avg_score"].round(2).tolist(),
        "avg_violations":  monthly["avg_violations"].round(2).tolist(),
    })


# ─── /data/inspections ────────────────────────────────────────────────────────
@app.get("/data/inspections", tags=["Data"])
def inspections(
    page:    int = Query(1, ge=1),
    size:    int = Query(50, ge=1, le=500),
    grade:   Optional[str]  = Query(None),
    cuisine: Optional[str]  = Query(None),
    min_score: Optional[int] = Query(None),
    max_score: Optional[int] = Query(None),
):
    df = require_data().copy()

    if grade:
        df = df[df["grade"] == grade.upper()]
    if cuisine:
        df = df[df["cuisine"].str.contains(cuisine, case=False, na=False)]
    if min_score is not None:
        df = df[df["score"] >= min_score]
    if max_score is not None:
        df = df[df["score"] <= max_score]

    total = len(df)
    start = (page - 1) * size
    end   = start + size

    cols = ["camis", "dba", "cuisine", "zipcode", "inspection_date",
            "grade", "score", "num_violations", "num_critical"]
    cols = [c for c in cols if c in df.columns]

    slice_ = df[cols].iloc[start:end].copy()
    slice_["inspection_date"] = slice_["inspection_date"].astype(str)

    return {
        "total":   total,
        "page":    page,
        "size":    size,
        "pages":   int(np.ceil(total / size)),
        "records": nan_safe(slice_.to_dict(orient="records")),
    }


# ─── /model/train ─────────────────────────────────────────────────────────────
class TrainResponse(BaseModel):
    accuracy:  float
    f1_macro:  float
    report:    dict
    feature_importances: List[dict]

@app.post("/model/train", response_model=TrainResponse, tags=["Model"])
def train():
    if STATE["X"] is None:
        raise HTTPException(status_code=503, detail="Load data first via POST /data/load")

    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, f1_score, accuracy_score
    from imblearn.over_sampling import SMOTE

    X = STATE["X"].copy()
    y_raw = STATE["y"].copy()

    # ── Ensure y is clean integers with no NaNs ───────────────────────────────
    valid_mask = y_raw.notna()
    X     = X[valid_mask].reset_index(drop=True)
    y_raw = y_raw[valid_mask].reset_index(drop=True)
    y     = y_raw.astype(int)

    # ── Guard: need at least 2 classes ───────────────────────────────────────
    unique_classes = sorted(y.unique())
    if len(unique_classes) < 2:
        grade_map = {0: "A", 1: "B", 2: "C"}
        found = [grade_map.get(c, str(c)) for c in unique_classes]
        raise HTTPException(
            status_code=422,
            detail=(
                f"Training data only contains grade(s) {found} after filtering. "
                "Try calling POST /data/load?refresh=true to re-fetch fresh data."
            ),
        )

    # ── Train / test split (stratified when possible) ────────────────────────
    min_class_count = y.value_counts().min()
    stratify_arg    = y if min_class_count >= 5 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    # ── SMOTE oversampling on the training set only ───────────────────────────
    # k_neighbors must be < the size of the smallest class in the training data
    min_train_class = y_train.value_counts().min()
    k_neighbors     = min(5, min_train_class - 1)

    if k_neighbors >= 1 and len(y_train.unique()) >= 2:
        sm = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
        smote_applied = True
    else:
        X_train_bal, y_train_bal = X_train, y_train
        smote_applied = False

    log.info(f"Training set size before SMOTE: {len(y_train)}, after: {len(y_train_bal)}")
    log.info(f"Class distribution after SMOTE: {pd.Series(y_train_bal).value_counts().to_dict()}")

    # ── Train ─────────────────────────────────────────────────────────────────
    clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=4,
        learning_rate=0.1, random_state=42
    )
    clf.fit(X_train_bal, y_train_bal)

    # ── Evaluate on the ORIGINAL (unbalanced) test set ───────────────────────
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="macro", zero_division=0)

    grade_map    = {0: "A", 1: "B", 2: "C"}
    target_names = [grade_map[c] for c in sorted(clf.classes_)]
    report = classification_report(
        y_test, y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    importances = sorted(
        [{"feature": f, "importance": round(float(i), 5)}
         for f, i in zip(X.columns, clf.feature_importances_)],
        key=lambda x: x["importance"], reverse=True
    )[:20]

    STATE["model"]        = clf
    STATE["feature_cols"] = list(X.columns)

    result = nan_safe({k: v for k, v in report.items()
                       if k in target_names + ["accuracy"]})
    result["smote_applied"] = smote_applied

    return TrainResponse(
        accuracy=round(acc, 4),
        f1_macro=round(f1, 4),
        report=result,
        feature_importances=importances,
    )


# ─── /model/predict ───────────────────────────────────────────────────────────
class PredictInput(BaseModel):
    score:          float  = Field(..., ge=0, le=200, description="Inspection score")
    num_violations: int    = Field(..., ge=0)
    num_critical:   int    = Field(..., ge=0)
    cuisine:        str    = Field(..., description="e.g. 'American'")
    month:          int    = Field(..., ge=1, le=12)

class PredictResponse(BaseModel):
    predicted_grade: str
    probabilities:   dict

@app.post("/model/predict", response_model=PredictResponse, tags=["Model"])
def predict(inp: PredictInput):
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Train the model first via POST /model/train")

    clf   = STATE["model"]
    fcols = STATE["feature_cols"]

    row = {c: 0.0 for c in fcols}

    # Fill known numeric fields
    row["score"]           = inp.score
    row["num_violations"]  = inp.num_violations
    row["num_critical"]    = inp.num_critical
    row["num_not_critical"]= max(0, inp.num_violations - inp.num_critical)
    row["critical_ratio"]  = inp.num_critical / max(inp.num_violations, 1)
    row["has_critical"]    = int(inp.num_critical > 0)
    row["month"]           = inp.month
    row["quarter"]         = (inp.month - 1) // 3 + 1
    row["day_of_week"]     = 0
    row["is_weekend"]      = 0

    # Cuisine one-hot
    cuisine_col = f"cui_{inp.cuisine}"
    if cuisine_col in row:
        row[cuisine_col] = 1.0

    X_new = pd.DataFrame([row])[fcols]
    pred  = clf.predict(X_new)[0]
    proba = clf.predict_proba(X_new)[0]

    grade_map  = {0: "A", 1: "B", 2: "C"}
    class_map  = {i: g for i, g in grade_map.items()
                  if i < len(clf.classes_)}

    return PredictResponse(
        predicted_grade=grade_map.get(pred, "?"),
        probabilities={
            grade_map[int(c)]: round(float(p), 4)
            for c, p in zip(clf.classes_, proba)
        },
    )


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
