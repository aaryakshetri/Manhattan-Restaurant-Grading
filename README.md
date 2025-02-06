# NYC Restaurant Inspections — Manhattan 2024

ML-ready pipeline + FastAPI backend + Streamlit dashboard for the
DOHMH New York City Restaurant Inspection dataset.

## Project structure

```
restaurant_inspection/
├── data_pipeline.py      # Fetch → clean → aggregate → feature engineering
├── api.py                # FastAPI backend (8 data endpoints + train + predict)
├── streamlit_app.py      # Streamlit dashboard (connects to FastAPI)
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set an NYC Open Data App Token to avoid rate limits
#    Register at: https://data.cityofnewyork.us/profile/app_tokens
echo "NYC_APP_TOKEN=your_token_here" > .env
```

## Running

### Terminal 1 — FastAPI backend
```bash
uvicorn api:app --reload --port 8000
```
API docs auto-generated at: http://localhost:8000/docs

### Terminal 2 — Streamlit dashboard
```bash
streamlit run streamlit_app.py
```
Dashboard opens at: http://localhost:8501

## Usage workflow

1. Open the Streamlit dashboard in your browser
2. Click **"⬇ Load / Refresh Data"** in the sidebar
   - First run: fetches from NYC Open Data API (~30 sec, caches to CSV)
   - Subsequent runs: loads from local cache (instant)
3. Explore all charts and KPIs
4. Click **"🤖 Train Classifier"** to fit the Gradient Boosting model
5. Use the **Grade Predictor** form at the bottom of the dashboard

## FastAPI endpoints

| Method | Path                   | Description                          |
|--------|------------------------|--------------------------------------|
| GET    | /health                | Liveness + data-loaded status        |
| POST   | /data/load             | Trigger pipeline; `?refresh=true` re-fetches |
| GET    | /data/summary          | Top-level KPIs                       |
| GET    | /data/grades           | Grade distribution                   |
| GET    | /data/scores           | Score histogram + by-grade stats     |
| GET    | /data/violations       | Top violation codes                  |
| GET    | /data/cuisine          | Grade breakdown by cuisine           |
| GET    | /data/trends           | Monthly inspection trend             |
| GET    | /data/inspections      | Paginated, filterable records        |
| POST   | /model/train           | Train Gradient Boosting classifier   |
| POST   | /model/predict         | Predict grade for new inspection     |

## Data pipeline steps

1. **Fetch** — Socrata API with SoQL filter for Manhattan + 2024 dates, paginated
2. **Clean** — type coercions, drop 1900-01-01 rows, filter to initial cycle inspections, keep A/B/C grades only
3. **Aggregate** — collapse one-row-per-violation → one-row-per-inspection
4. **Engineer** — datetime features, critical ratio, score buckets, cuisine + zipcode encoding

## Caveats

- `SCORE` is updated post-adjudication — may differ from inspection-day score
- `GRADE` of N/Z/P (pending) is excluded from modelling
- Only `Cycle Inspection / Initial Inspection` type retained for clean signal
- Re-inspect with `?refresh=true` to pull the latest data from the API
