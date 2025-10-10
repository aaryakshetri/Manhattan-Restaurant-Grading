"""
streamlit_app.py
────────────────
Streamlit dashboard for the Manhattan 2024 DOHMH restaurant inspection data.
Connects to the FastAPI backend at http://localhost:8000.

Run: streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Config ───────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="NYC Restaurant Inspections · Manhattan 2024",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Theme / palette ──────────────────────────────────────────────────────────
GRADE_COLORS = {"A": "#2ECC71", "B": "#F39C12", "C": "#E74C3C"}
BG_COLOR     = "#0F1117"
CARD_COLOR   = "#1A1D27"
TEXT_COLOR   = "#E8E8F0"
ACCENT       = "#4FACFE"

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Mono, monospace", color=TEXT_COLOR, size=12),
    xaxis=dict(gridcolor="#2A2D3A", linecolor="#2A2D3A"),
    yaxis=dict(gridcolor="#2A2D3A", linecolor="#2A2D3A"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    colorway=["#4FACFE", "#2ECC71", "#F39C12", "#E74C3C",
              "#9B59B6", "#1ABC9C", "#E67E22"],
    margin=dict(l=40, r=20, t=40, b=40),
)

def tpl(**overrides):
    """Return base layout dict with any per-chart overrides merged in."""
    layout = dict(PLOTLY_BASE)
    layout.update(overrides)
    return layout

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=Space+Grotesk:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #0F1117;
    color: #E8E8F0;
}
.stApp { background-color: #0F1117; }

/* KPI cards */
.kpi-card {
    background: linear-gradient(135deg, #1A1D27 0%, #16192290 100%);
    border: 1px solid #2A2D3A;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.5rem;
}
.kpi-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #7A7D8F;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1;
    color: #4FACFE;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #7A7D8F;
    margin-top: 0.25rem;
}
.grade-a { color: #2ECC71 !important; }
.grade-b { color: #F39C12 !important; }
.grade-c { color: #E74C3C !important; }

/* Section header */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #4FACFE;
    margin: 1.8rem 0 0.8rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #2A2D3A;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #13151F !important;
    border-right: 1px solid #2A2D3A;
}
section[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #4FACFE, #00F2FE);
    color: #0F1117;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    width: 100%;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    opacity: 0.85;
}

/* Dataframe */
.stDataFrame { background: #1A1D27; border-radius: 8px; }

/* Status badge */
.status-ok   { color: #2ECC71; font-family: monospace; }
.status-warn { color: #F39C12; font-family: monospace; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def api(path: str, method="get", **kwargs):
    try:
        r = getattr(requests, method)(f"{API_BASE}{path}", timeout=60, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot reach the FastAPI backend at `localhost:8000`. "
                 "Run `uvicorn api:app --reload` first.")
        st.stop()
    except Exception as e:
        st.error(f"API error: {e}")
        return None

def kpi(label: str, value, sub: str = "", css_class: str = ""):
    cls = f"kpi-value {css_class}"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="{cls}">{value}</div>
        {'<div class="kpi-sub">' + sub + '</div>' if sub else ''}
    </div>""", unsafe_allow_html=True)

def section(title: str):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍽️ NYC Inspections")
    st.markdown("<small style='color:#7A7D8F'>Manhattan · 2024 · DOHMH</small>",
                unsafe_allow_html=True)
    st.divider()

    health = api("/health")
    if health:
        loaded = health.get("data_loaded", False)
        rows   = health.get("rows", 0)
        if loaded:
            st.markdown(f"<span class='status-ok'>● DATA LOADED</span> "
                        f"<br><small>{rows:,} inspections</small>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<span class='status-warn'>● NOT LOADED</span>",
                        unsafe_allow_html=True)

    st.divider()

    if st.button("⬇  Load / Refresh Data"):
        with st.spinner("Loading data pipeline…"):
            resp = api("/data/load", method="post")
        if resp:
            st.success(f"✅ {resp['rows']:,} inspections loaded")
            st.rerun()

    if st.button("🤖  Train Classifier"):
        with st.spinner("Training gradient boosting model…"):
            resp = api("/model/train", method="post")
        if resp:
            st.success(
                f"✅ Accuracy: **{resp['accuracy']:.1%}** · "
                f"F1: **{resp['f1_macro']:.1%}**"
            )

    st.divider()
    st.markdown("<small style='color:#4A4D5F'>Data: NYC Open Data<br>"
                "Model: Gradient Boosting<br>"
                "Stack: FastAPI + Streamlit</small>",
                unsafe_allow_html=True)


# ─── Require data ─────────────────────────────────────────────────────────────
health = api("/health")
if not health or not health.get("data_loaded"):
    st.markdown("## 🍽️ NYC Restaurant Inspections")
    st.info("👈 Click **Load / Refresh Data** in the sidebar to begin.")
    st.stop()


# ─── Fetch all dashboard data ─────────────────────────────────────────────────
@st.cache_data(ttl=120)
def get_summary():    return api("/data/summary")
@st.cache_data(ttl=120)
def get_grades():     return api("/data/grades")
@st.cache_data(ttl=120)
def get_scores():     return api("/data/scores")
@st.cache_data(ttl=120)
def get_violations(): return api("/data/violations")
@st.cache_data(ttl=120)
def get_cuisine():    return api("/data/cuisine")
@st.cache_data(ttl=120)
def get_trends():     return api("/data/trends")

summary    = get_summary()
grades     = get_grades()
scores     = get_scores()
violations = get_violations()
cuisine    = get_cuisine()
trends     = get_trends()


# ─── Page header ─────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-family:"IBM Plex Mono",monospace; font-size:1.8rem;
            color:#4FACFE; margin-bottom:0;'>
    NYC Restaurant Inspections
</h1>
<p style='color:#7A7D8F; font-size:0.9rem; margin-top:0.2rem;'>
    Manhattan · 2024 · DOHMH Cycle Inspection / Initial
</p>
""", unsafe_allow_html=True)


# ─── KPI Row ──────────────────────────────────────────────────────────────────
section("Overview")
c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1: kpi("Inspections",   f"{summary['total_inspections']:,}")
with c2: kpi("Restaurants",   f"{summary['unique_restaurants']:,}")
with c3: kpi("Grade A",       f"{summary['pct_grade_a']}%",
             f"{summary['grade_distribution'].get('A',0):,} establishments",
             "grade-a")
with c4: kpi("Avg Score",     f"{summary['avg_score']:.1f}",
             "lower = better")
with c5: kpi("Avg Violations",f"{summary['avg_violations']:.1f}",
             "per inspection")
with c6: kpi("% Has Critical",f"{summary['pct_has_critical']}%",
             "critical flag set")


# ─── Grade distribution + Score distribution ──────────────────────────────────
section("Grade & Score Distribution")
col_l, col_r = st.columns([1, 2])

with col_l:
    # Donut chart
    fig_donut = go.Figure(go.Pie(
        labels=grades["labels"],
        values=grades["counts"],
        hole=0.65,
        marker_colors=[GRADE_COLORS.get(g, ACCENT) for g in grades["labels"]],
        textinfo="label+percent",
        textfont=dict(size=13),
        hovertemplate="%{label}: %{value:,} inspections<extra></extra>",
    ))
    fig_donut.add_annotation(
        text=f"<b>{summary['pct_grade_a']}%</b><br>Grade A",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=16, color=TEXT_COLOR),
    )
    fig_donut.update_layout(
        **tpl(title="Grade Distribution", showlegend=True, height=300,
              margin=dict(l=10, r=10, t=40, b=10)),
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col_r:
    # Score histogram with grade bands
    edges  = scores["bin_edges"]
    counts = scores["counts"]
    mids   = [(edges[i] + edges[i+1]) / 2 for i in range(len(counts))]

    def grade_color(x):
        if x <= 13:  return GRADE_COLORS["A"]
        if x <= 27:  return GRADE_COLORS["B"]
        return GRADE_COLORS["C"]

    bar_colors = [grade_color(m) for m in mids]

    fig_hist = go.Figure(go.Bar(
        x=mids, y=counts,
        marker_color=bar_colors,
        marker_line_width=0,
        hovertemplate="Score ~%{x:.0f}: %{y:,} inspections<extra></extra>",
    ))

    # Vertical grade thresholds
    for threshold, label in [(13, "A/B"), (27, "B/C")]:
        fig_hist.add_vline(x=threshold, line_dash="dash",
                           line_color="#7A7D8F", line_width=1)
        fig_hist.add_annotation(x=threshold, yref="paper", y=0.95,
                                 text=label, showarrow=False,
                                 font=dict(size=10, color="#7A7D8F"))

    fig_hist.update_layout(
        **tpl(title="Score Distribution (green ≤13 = A, yellow 14-27 = B, red 28+ = C)",
              xaxis_title="Inspection Score", yaxis_title="Count",
              height=300, bargap=0.05),
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# ─── Monthly trend ────────────────────────────────────────────────────────────
section("Monthly Inspection Trends")

fig_trend = make_subplots(
    rows=2, cols=1, shared_xaxes=True,
    row_heights=[0.6, 0.4],
    subplot_titles=["Inspections by Grade", "Avg Score per Month"],
)

for grade, color in GRADE_COLORS.items():
    key = f"grade_{grade.lower()}"
    if key in trends:
        fig_trend.add_trace(go.Bar(
            x=trends["months"], y=trends[key],
            name=f"Grade {grade}",
            marker_color=color,
            hovertemplate="%{x}: %{y:,}<extra>Grade " + grade + "</extra>",
        ), row=1, col=1)

fig_trend.add_trace(go.Scatter(
    x=trends["months"], y=trends["avg_score"],
    mode="lines+markers",
    line=dict(color=ACCENT, width=2),
    marker=dict(size=6),
    name="Avg Score",
    hovertemplate="%{x}: %{y:.1f}<extra>Avg Score</extra>",
), row=2, col=1)

fig_trend.update_layout(
    **tpl(barmode="stack", height=420, showlegend=True),
)
st.plotly_chart(fig_trend, use_container_width=True)


# ─── Cuisine breakdown ───────────────────────────────────────────────────────
section("Grade Performance by Cuisine")
cuisine_df = pd.DataFrame(cuisine["cuisines"])

fig_cuisine = go.Figure()
for grade, color in GRADE_COLORS.items():
    fig_cuisine.add_trace(go.Bar(
        y=cuisine_df["cuisine"],
        x=cuisine_df[f"pct_{grade}"],
        name=f"Grade {grade}",
        orientation="h",
        marker_color=color,
        hovertemplate="%{y}: %{x:.1f}%<extra>Grade " + grade + "</extra>",
    ))

fig_cuisine.update_layout(
    **tpl(barmode="stack", title="Grade % Breakdown by Cuisine Type (top 15)",
          xaxis_title="% of Inspections", height=500,
          yaxis=dict(autorange="reversed", gridcolor="#2A2D3A", linecolor="#2A2D3A")),
)
st.plotly_chart(fig_cuisine, use_container_width=True)


# ─── Violations ──────────────────────────────────────────────────────────────
section("Violation Analysis")
col_v1, col_v2 = st.columns([2, 1])

with col_v1:
    fig_viol = go.Figure(go.Bar(
        x=violations["counts"],
        y=violations["violation_codes"],
        orientation="h",
        marker_color=ACCENT,
        hovertemplate="Code %{y}: %{x:,} citations<extra></extra>",
    ))
    fig_viol.update_layout(
        **tpl(title="Top Violation Codes (all 2024 initial inspections)",
              xaxis_title="Citations", height=420,
              yaxis=dict(autorange="reversed", gridcolor="#2A2D3A", linecolor="#2A2D3A")),
    )
    st.plotly_chart(fig_viol, use_container_width=True)

with col_v2:
    section("Avg Violations by Grade")
    avg_viol = violations.get("avg_violations_by_grade", {})
    avg_crit = violations.get("avg_critical_by_grade", {})
    for g in ["A", "B", "C"]:
        v = avg_viol.get(g)
        c = avg_crit.get(g)
        if v is not None:
            kpi(
                f"Grade {g} — avg violations",
                f"{v:.1f}",
                f"{c:.1f} critical avg" if c else "",
                f"grade-{g.lower()}",
            )


# ─── Score box plots per cuisine ─────────────────────────────────────────────
section("Score Distribution by Cuisine")
cuisine_df_sorted = cuisine_df.sort_values("avg_score")

fig_bubble = go.Figure(go.Scatter(
    x=cuisine_df_sorted["avg_score"],
    y=cuisine_df_sorted["cuisine"],
    mode="markers",
    marker=dict(
        size=cuisine_df_sorted["count"] / cuisine_df_sorted["count"].max() * 50 + 10,
        color=cuisine_df_sorted["pct_A"],
        colorscale=[[0, "#E74C3C"], [0.5, "#F39C12"], [1, "#2ECC71"]],
        showscale=True,
        colorbar=dict(title="% Grade A"),
        line=dict(color="#2A2D3A", width=1),
    ),
    text=cuisine_df_sorted["cuisine"],
    hovertemplate=(
        "<b>%{text}</b><br>"
        "Avg score: %{x:.1f}<br>"
        "% Grade A: %{marker.color:.1f}%<br>"
        "<extra></extra>"
    ),
))
fig_bubble.update_layout(
    **tpl(title="Avg Score vs % Grade A — bubble size = # inspections",
          xaxis_title="Avg Inspection Score (lower is better)", height=440,
          yaxis=dict(autorange="reversed", gridcolor="#2A2D3A", linecolor="#2A2D3A")),
)
st.plotly_chart(fig_bubble, use_container_width=True)


# ─── Grade predictor ─────────────────────────────────────────────────────────
section("Grade Predictor (requires trained model)")
st.markdown("<small style='color:#7A7D8F'>Train the model in the sidebar first.</small>",
            unsafe_allow_html=True)

with st.form("predict_form"):
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        p_score      = st.number_input("Inspection Score", 0, 150, 12)
        p_violations = st.number_input("Total Violations", 0, 40, 3)
    with pc2:
        p_critical = st.number_input("Critical Violations", 0, 20, 1)
        p_month    = st.selectbox("Inspection Month",
                                  list(range(1, 13)),
                                  format_func=lambda m: [
                                      "Jan","Feb","Mar","Apr","May","Jun",
                                      "Jul","Aug","Sep","Oct","Nov","Dec"
                                  ][m-1])
    with pc3:
        p_cuisine = st.text_input("Cuisine Type", "American")

    submitted = st.form_submit_button("🔮  Predict Grade")
    if submitted:
        resp = api("/model/predict", method="post", json={
            "score": p_score, "num_violations": p_violations,
            "num_critical": p_critical, "cuisine": p_cuisine,
            "month": p_month,
        })
        if resp:
            g     = resp["predicted_grade"]
            probs = resp["probabilities"]
            pcol1, pcol2 = st.columns([1, 2])
            with pcol1:
                css = f"grade-{g.lower()}"
                kpi("Predicted Grade", g, css_class=css)
            with pcol2:
                fig_proba = go.Figure(go.Bar(
                    x=list(probs.keys()),
                    y=list(probs.values()),
                    marker_color=[GRADE_COLORS.get(k, ACCENT) for k in probs],
                    hovertemplate="%{x}: %{y:.1%}<extra></extra>",
                ))
                fig_proba.update_layout(
                    **tpl(title="Grade Probabilities", yaxis_tickformat=".0%", height=200),
                )
                st.plotly_chart(fig_proba, use_container_width=True)


# ─── Paginated data table ─────────────────────────────────────────────────────
section("Browse Inspections")
filt_c1, filt_c2, filt_c3, filt_c4 = st.columns(4)
with filt_c1:
    f_grade = st.selectbox("Grade", ["All", "A", "B", "C"])
with filt_c2:
    f_cuisine = st.text_input("Cuisine contains", "")
with filt_c3:
    f_min = st.number_input("Min score", 0, 200, 0)
with filt_c4:
    f_max = st.number_input("Max score", 0, 200, 200)

page = st.number_input("Page", 1, 999, 1)

params = dict(page=page, size=50)
if f_grade != "All": params["grade"]   = f_grade
if f_cuisine:        params["cuisine"] = f_cuisine
if f_min > 0:        params["min_score"] = f_min
if f_max < 200:      params["max_score"] = f_max

result = api("/data/inspections", params=params)
if result:
    st.markdown(
        f"<small style='color:#7A7D8F'>"
        f"Showing {len(result['records'])} of {result['total']:,} results "
        f"(page {result['page']} / {result['pages']})</small>",
        unsafe_allow_html=True,
    )
    table_df = pd.DataFrame(result["records"])
    if not table_df.empty:
        st.dataframe(
            table_df.style.map(
                lambda g: f"color: {GRADE_COLORS.get(g, TEXT_COLOR)}",
                subset=["grade"] if "grade" in table_df.columns else []
            ),
            use_container_width=True,
            height=400,
        )
