"""
Telecom Churn Shield — ML Predictor
Standalone Streamlit Community Cloud application for real-time and batch
telecom customer churn prediction. Loads model/churn_model.pkl and
model/feature_columns.json directly via relative paths (no FastAPI server needed).

Author: Pranay Oberoi (Roll No: 2410998563 | Section: 5B | CSE - AIFT)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

RAW_FEATURES = [
    "SeniorCitizen",
    "tenure_robust",
    "MonthlyCharges_robust",
    "TotalCharges_robust",
    "InternetService_ordinal",
    "avg_monthly_spend",
    "contract_length_months",
    "num_addon_services",
    "Contract",
    "PaymentMethod",
]

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "churn_model.pkl"
FEATURES_PATH = ROOT / "model" / "feature_columns.json"
DATA_PATH = ROOT / "data" / "customer_churn_gold.csv"

st.set_page_config(
    page_title="Telecom Churn Shield — ML Predictor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    :root {
        --bg: #f8fafc;
        --surface: #ffffff;
        --ink: #0f172a;
        --muted: #64748b;
        --border: #e2e8f0;
        --brand: #0e7490;
        --brand-light: #ecfeff;
        --danger: #dc2626;
        --warning: #d97706;
        --success: #059669;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .stApp {
        background: var(--bg) !important;
        color: var(--ink) !important;
    }
    [data-testid="stHeader"] {
        background: var(--bg) !important;
    }
    [data-testid="stToolbar"] * {
        color: var(--muted) !important;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1320px;
    }
    h1, h2, h3 {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        letter-spacing: -0.02em;
    }

    /* Force crisp dark text on light main canvas even when Streamlit runs in Dark Mode */
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] p,
    [data-testid="stMain"] label,
    [data-testid="stMain"] li,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
        color: #0f172a;
    }
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    /* Keep white text inside dark hero banner & badges */
    .hero-card h1, .hero-card p, .hero-card b, .hero-card .pill {
        color: #f8fafc !important;
    }
    .hero-card p {
        color: #cbd5e1 !important;
    }
    .risk-badge {
        color: #ffffff !important;
    }
    /* Inputs, selects, number inputs, file uploader on light canvas */
    [data-testid="stMain"] [data-baseweb="input"],
    [data-testid="stMain"] [data-baseweb="base-input"],
    [data-testid="stMain"] [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
        color: #0f172a !important;
    }
    [data-testid="stMain"] [data-baseweb="input"] input,
    [data-testid="stMain"] [data-baseweb="select"] span,
    [data-testid="stMain"] [data-baseweb="select"] div {
        color: #0f172a !important;
    }
    [data-testid="stMain"] [data-baseweb="select"] svg {
        fill: #334155 !important;
    }
    [data-testid="stMain"] [data-testid="stNumberInputStepDown"],
    [data-testid="stMain"] [data-testid="stNumberInputStepUp"] {
        background-color: #f1f5f9 !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important;
        border: 1.5px dashed #94a3b8 !important;
        color: #0f172a !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] * {
        color: #334155 !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button {
        background-color: #0f172a !important;
        color: #ffffff !important;
        border: none !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button * {
        color: #ffffff !important;
    }
    [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border-color: #e2e8f0 !important;
        border-radius: 12px !important;
    }
    [data-testid="stMain"] div.stButton > button,
    [data-testid="stMain"] .stDownloadButton > button {
        background-color: #0f172a !important;
        color: #ffffff !important;
        border: 1px solid #0f172a !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMain"] div.stButton > button *,
    [data-testid="stMain"] .stDownloadButton > button * {
        color: #ffffff !important;
    }
    [data-testid="stMain"] div.stButton > button:hover,
    [data-testid="stMain"] .stDownloadButton > button:hover {
        background-color: #0e7490 !important;
        border-color: #0e7490 !important;
    }
    /* Slider value ticks readable */
    [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stMain"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {
        color: #475569 !important;
    }
    /* Sidebar inputs stay readable on dark sidebar */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #1e293b !important;
        border-color: #334155 !important;
    }

    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background: #0f172a;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #1e293b !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #94a3b8 !important;
    }
    [data-testid="stSidebar"] code {
        background: #1e293b !important;
        color: #38bdf8 !important;
        border-radius: 4px;
        padding: 1px 6px;
    }
    .sb-brand {
        padding: 0.2rem 0 0.6rem 0;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 0.9rem;
    }
    .sb-brand-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0;
    }
    .sb-brand-sub {
        font-size: 0.78rem;
        color: #94a3b8 !important;
        margin: 0.15rem 0 0 0;
    }
    .sb-stat {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        margin-bottom: 0.55rem;
    }
    .sb-stat-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8 !important;
        font-weight: 600;
    }
    .sb-stat-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc !important;
        margin-top: 0.15rem;
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(125deg, #0f172a 0%, #164e63 58%, #0e7490 100%);
        padding: 1.75rem 2.1rem;
        border-radius: 16px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px -12px rgba(15, 23, 42, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
    }
    .hero-card p {
        margin: 0.45rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.94rem;
    }
    .hero-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        align-items: center;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.36rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #f8fafc;
        backdrop-filter: blur(6px);
    }
    .pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        display: inline-block;
    }

    /* KPI row */
    .kpi-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-top: 3px solid var(--accent, var(--brand));
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--muted);
    }
    .kpi-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--ink);
        line-height: 1.2;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: var(--muted);
        margin-top: 0.15rem;
    }

    /* Section cards */
    .panel-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .panel-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--ink);
        margin: 0 0 0.25rem 0;
    }
    .panel-desc {
        font-size: 0.84rem;
        color: var(--muted);
        margin: 0 0 0.9rem 0;
    }

    /* Risk status card */
    .risk-panel {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-top: 0.4rem;
        border: 1px solid transparent;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.03em;
    }
    .risk-action {
        font-size: 0.88rem;
        margin-top: 0.55rem;
        line-height: 1.5;
    }

    /* Tabs */
    [data-baseweb="tab-list"] {
        gap: 6px;
        background: #ffffff;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border);
        margin-bottom: 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 0.55rem 1.1rem !important;
        font-weight: 600 !important;
        color: var(--muted) !important;
        background: transparent !important;
        transition: all 0.15s ease;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #0f172a !important;
        color: #ffffff !important;
    }
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Footer */
    .app-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border);
        font-size: 0.8rem;
        color: var(--muted);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _train_fresh_model():
    """Retrain RandomForestClassifier on gold dataset using model/train_model.py logic."""
    df = pd.read_csv(DATA_PATH)
    X = df[RAW_FEATURES].copy()
    X = pd.get_dummies(X, columns=["Contract", "PaymentMethod"], drop_first=True)
    y = (df["Churn"] == "Yes").astype(int)

    X_train, _X_test, y_train, _y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    feature_columns = list(X.columns)

    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        FEATURES_PATH.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    except OSError:
        # Read-only cloud filesystems still return the freshly trained in-memory model.
        pass

    return model, feature_columns


@st.cache_resource
def load_artifacts():
    try:
        if MODEL_PATH.exists() and FEATURES_PATH.exists():
            model = joblib.load(MODEL_PATH)
            feature_columns = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
            _probe = pd.DataFrame([{c: 0.0 for c in feature_columns}], columns=feature_columns)
            model.predict_proba(_probe)
            return model, feature_columns
    except Exception:
        pass
    return _train_fresh_model()


@st.cache_data
def load_reference_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def compute_robust_scalers(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    scalers = {}
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        med = float(df[col].median())
        q75 = float(df[col].quantile(0.75))
        q25 = float(df[col].quantile(0.25))
        iqr = (q75 - q25) or 1.0
        scalers[col] = (med, iqr)
    return scalers


def encode_customer_row(
    senior_citizen: int,
    tenure: int,
    monthly_charges: float,
    total_charges: float,
    internet_service: str,
    num_addon_services: int,
    contract: str,
    payment_method: str,
    scalers: dict[str, tuple[float, float]],
    feature_columns: list[str],
) -> pd.DataFrame:
    internet_map = {"No": 0, "DSL": 1, "Fiber optic": 2}
    contract_months = {"Month-to-month": 1, "One year": 12, "Two year": 24}

    t_med, t_iqr = scalers["tenure"]
    m_med, m_iqr = scalers["MonthlyCharges"]
    tot_med, tot_iqr = scalers["TotalCharges"]

    row = {col: 0.0 for col in feature_columns}
    row["SeniorCitizen"] = float(senior_citizen)
    row["tenure_robust"] = (tenure - t_med) / t_iqr
    row["MonthlyCharges_robust"] = (monthly_charges - m_med) / m_iqr
    row["TotalCharges_robust"] = (total_charges - tot_med) / tot_iqr
    row["InternetService_ordinal"] = float(internet_map[internet_service])
    row["avg_monthly_spend"] = total_charges / max(tenure, 1)
    row["contract_length_months"] = float(contract_months[contract])
    row["num_addon_services"] = float(num_addon_services)

    contract_col = f"Contract_{contract}"
    if contract_col in row:
        row[contract_col] = 1.0

    payment_col = f"PaymentMethod_{payment_method}"
    if payment_col in row:
        row[payment_col] = 1.0

    return pd.DataFrame([row], columns=feature_columns)


def style_plot(fig, height: int = 340, showlegend: bool = True):
    fig.update_layout(
        height=height,
        showlegend=showlegend,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#0f172a", size=12),
        title_font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=15),
        legend=dict(font=dict(color="#334155")),
        xaxis=dict(color="#334155", tickfont=dict(color="#334155"), title_font=dict(color="#0f172a"), gridcolor="#e2e8f0"),
        yaxis=dict(color="#334155", tickfont=dict(color="#334155"), title_font=dict(color="#0f172a"), gridcolor="#e2e8f0"),
    )
    return fig


def kpi_html(label: str, value: str, sub: str, accent: str) -> str:
    return (
        f'<div class="kpi-card" style="--accent:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


def main():
    model, feature_columns = load_artifacts()
    df_ref = load_reference_data()
    scalers = compute_robust_scalers(df_ref)
    churn_rate = (df_ref["Churn"] == "Yes").mean() * 100

    # --- Sidebar Control Center ---
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <p class="sb-brand-title">🛡️ Churn Shield</p>
                <p class="sb-brand-sub">ML Retention Intelligence Console</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Decision Settings**")
        threshold = st.slider(
            "Classification Threshold",
            0.10, 0.90, 0.50, 0.05,
            help="Probability cutoff above which a customer is flagged as CHURN.",
        )
        st.divider()
        st.markdown(
            f"""
            <div class="sb-stat">
                <div class="sb-stat-label">Algorithm</div>
                <div class="sb-stat-val">Random Forest</div>
            </div>
            <div class="sb-stat">
                <div class="sb-stat-label">Reference Customers</div>
                <div class="sb-stat-val">{len(df_ref):,}</div>
            </div>
            <div class="sb-stat">
                <div class="sb-stat-label">Encoded Features</div>
                <div class="sb-stat-val">{len(feature_columns)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption(
            "Loads `model/churn_model.pkl` with automatic version-safe retraining "
            "fallback for Streamlit Community Cloud."
        )
        st.caption("Pranay Oberoi • 2410998563 • Sec 5B • CSE–AIFT")

    # --- Hero Banner ---
    st.markdown(
        """
        <div class="hero-card">
            <div>
                <h1>🛡️ Telecom Churn Shield — ML Predictor</h1>
                <p>Real-time &amp; batch customer retention intelligence powered by Random Forest • <b>Pranay Oberoi</b> (Roll No: 2410998563 | Sec 5B | CSE–AIFT)</p>
            </div>
            <div class="hero-pills">
                <span class="pill"><span class="pill-dot"></span>Model Live</span>
                <span class="pill">~79.2% Test Accuracy</span>
                <span class="pill">Streamlit Cloud</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Executive KPI Strip ---
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_html("Reference Dataset", f"{len(df_ref):,}", "Gold-layer telecom accounts", "#0e7490"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Baseline Churn Rate", f"{churn_rate:.1f}%", "Historical churn incidence", "#dc2626"), unsafe_allow_html=True)
    k3.markdown(kpi_html("Model Features", f"{len(feature_columns)}", "Robust-scaled & one-hot encoded", "#2563eb"), unsafe_allow_html=True)
    k4.markdown(kpi_html("Active Threshold", f"{int(threshold * 100)}%", "Adjustable risk decision cutoff", "#059669"), unsafe_allow_html=True)

    # --- Main Navigation Tabs ---
    tab_single, tab_batch, tab_insights = st.tabs(
        ["🎯 Single Customer Predictor", "📂 Batch CSV Scoring", "📊 Dataset & Model Insights"]
    )

    # ── TAB 1: SINGLE CUSTOMER PREDICTOR ──────────────────────────────────────
    with tab_single:
        col1, col2 = st.columns([1.08, 1.0], gap="large")
        with col1:
            st.markdown(
                '<div class="panel-card"><p class="panel-title">Customer Profile Inputs</p>'
                '<p class="panel-desc">Adjust account tenure, billing, contract, and service mix to simulate real-time churn risk.</p></div>',
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                c1, c2 = st.columns(2)
                with c1:
                    senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                    tenure = st.slider("Tenure (months)", 0, 72, 12)
                    monthly_charges = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=130.0, value=78.50, step=0.5)
                    default_total = round(monthly_charges * max(tenure, 1), 2)
                    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=default_total, step=10.0)
                with c2:
                    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                    payment_method = st.selectbox(
                        "Payment Method",
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)",
                        ],
                    )
                    num_addons = st.slider("Add-on Services", 0, 6, 1, help="Security, backup, device protection, tech support, streaming.")

                avg_spend = total_charges / max(tenure, 1)
                st.caption(f"Derived Avg Monthly Spend: **${avg_spend:.2f}/mo** • Contract Term: **{ {'Month-to-month': 1, 'One year': 12, 'Two year': 24}[contract] } month(s)**")

        with col2:
            st.markdown(
                '<div class="panel-card"><p class="panel-title">Live Churn Risk Assessment</p>'
                '<p class="panel-desc">Probability score computed directly against the active decision threshold.</p></div>',
                unsafe_allow_html=True,
            )
            X_row = encode_customer_row(
                senior, tenure, monthly_charges, total_charges,
                internet_service, num_addons, contract, payment_method,
                scalers, feature_columns,
            )
            prob = float(model.predict_proba(X_row)[0][1])
            pred = "CHURN" if prob >= threshold else "RETAIN"
            delta_pts = (prob - threshold) * 100

            if prob >= 0.70:
                panel_bg, panel_border, badge_bg, badge_fg, risk_label, bar_color = (
                    "#fef2f2", "#fecaca", "#dc2626", "#ffffff", "HIGH CHURN RISK", "#dc2626"
                )
                action = "Prioritize proactive retention offer: 1-year contract upgrade discount, loyalty credits, and dedicated support callback."
            elif prob >= threshold:
                panel_bg, panel_border, badge_bg, badge_fg, risk_label, bar_color = (
                    "#fffbeb", "#fde68a", "#d97706", "#ffffff", "MODERATE CHURN RISK", "#d97706"
                )
                action = "Enroll customer in automated retention outreach and recommend value-bundled add-on services."
            else:
                panel_bg, panel_border, badge_bg, badge_fg, risk_label, bar_color = (
                    "#ecfdf5", "#a7f3d0", "#059669", "#ffffff", "LOW CHURN RISK", "#059669"
                )
                action = "Account health is strong. Maintain standard engagement and periodic satisfaction check-ins."

            with st.container(border=True):
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=prob * 100,
                        number={"suffix": "%", "font": {"size": 38, "color": "#0f172a", "family": "Plus Jakarta Sans"}},
                        delta={"reference": threshold * 100, "suffix": " pts", "increasing": {"color": "#dc2626"}, "decreasing": {"color": "#059669"}},
                        title={"text": "Predicted Churn Probability", "font": {"size": 14, "color": "#64748b"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                            "bar": {"color": bar_color, "thickness": 0.28},
                            "bgcolor": "#f8fafc",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, threshold * 100], "color": "#d1fae5"},
                                {"range": [threshold * 100, 70], "color": "#fef3c7"},
                                {"range": [70, 100], "color": "#fee2e2"},
                            ],
                            "threshold": {
                                "line": {"color": "#0f172a", "width": 3},
                                "thickness": 0.8,
                                "value": threshold * 100,
                            },
                        },
                    )
                )
                gauge.update_layout(
                    height=260,
                    margin=dict(l=24, r=24, t=42, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter, sans-serif"},
                )
                st.plotly_chart(gauge, use_container_width=True)

                st.markdown(
                    f"""
                    <div class="risk-panel" style="background:{panel_bg}; border-color:{panel_border};">
                        <span class="risk-badge" style="background:{badge_bg}; color:{badge_fg};">{pred} • {risk_label}</span>
                        <span style="font-size:0.82rem; color:#475569; margin-left:0.6rem; font-weight:600;">
                            {delta_pts:+.1f} pts vs threshold
                        </span>
                        <div class="risk-action" style="color:#1e293b;"><b>Recommended Action:</b> {action}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── TAB 2: BATCH CSV SCORING ──────────────────────────────────────────────
    with tab_batch:
        st.markdown(
            '<div class="panel-card"><p class="panel-title">Batch Customer Scoring Pipeline</p>'
            '<p class="panel-desc">Upload a gold-layer CSV file or run an instant demo scoring batch on 100 sampled customer records.</p></div>',
            unsafe_allow_html=True,
        )
        b_left, b_right = st.columns([2, 1])
        with b_left:
            uploaded = st.file_uploader("Upload Gold-Layer CSV", type=["csv"])
        with b_right:
            st.write("")
            st.write("")
            run_sample = st.button("⚡ Score Sample 100 Customers", type="primary", use_container_width=True)

        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif run_sample:
            batch_df = df_ref.sample(100, random_state=42).copy()
        else:
            batch_df = None

        if batch_df is not None:
            missing_raw = [c for c in RAW_FEATURES if c not in batch_df.columns]
            if missing_raw:
                st.error(f"Uploaded CSV is missing required columns: {missing_raw}")
            else:
                X_b = pd.get_dummies(
                    batch_df[RAW_FEATURES],
                    columns=["Contract", "PaymentMethod"],
                    drop_first=True,
                ).reindex(columns=feature_columns, fill_value=0)
                probs = model.predict_proba(X_b)[:, 1]
                out = batch_df.copy()
                out["churn_probability"] = (probs * 100).round(2)
                out["churn_prediction"] = ["CHURN" if p >= threshold else "RETAIN" for p in probs]

                n_churn = int((out["churn_prediction"] == "CHURN").sum())
                m1, m2, m3, m4 = st.columns(4)
                m1.markdown(kpi_html("Customers Scored", f"{len(out):,}", "Batch records processed", "#0e7490"), unsafe_allow_html=True)
                m2.markdown(kpi_html("Predicted Churners", f"{n_churn:,}", f"{(n_churn / len(out)) * 100:.1f}% of batch", "#dc2626"), unsafe_allow_html=True)
                m3.markdown(kpi_html("Retained Accounts", f"{len(out) - n_churn:,}", "Below active threshold", "#059669"), unsafe_allow_html=True)
                m4.markdown(kpi_html("Avg Churn Risk", f"{probs.mean() * 100:.1f}%", "Mean predicted probability", "#d97706"), unsafe_allow_html=True)

                fig_dist = px.histogram(
                    out, x="churn_probability", nbins=20, color="churn_prediction",
                    color_discrete_map={"CHURN": "#dc2626", "RETAIN": "#0e7490"},
                    title="Batch Churn Probability Distribution (%)",
                    labels={"churn_probability": "Churn Probability (%)"},
                )
                fig_dist.add_vline(x=threshold * 100, line_dash="dash", line_color="#0f172a", annotation_text="Threshold", annotation_font_color="#0f172a")
                style_plot(fig_dist, height=280)
                fig_dist.update_layout(margin=dict(l=20, r=20, t=44, b=20))
                st.plotly_chart(fig_dist, use_container_width=True)

                st.dataframe(
                    out.head(30),
                    use_container_width=True,
                    column_config={
                        "churn_probability": st.column_config.ProgressColumn(
                            "Churn Risk (%)",
                            format="%.1f%%",
                            min_value=0,
                            max_value=100,
                        ),
                    },
                )
                st.download_button(
                    "⬇️ Download Scored CSV Report",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="telecom_churn_shield_scored.csv",
                    mime="text/csv",
                    type="primary",
                )

    # ── TAB 3: DATASET & MODEL INSIGHTS ───────────────────────────────────────
    with tab_insights:
        st.markdown(
            '<div class="panel-card"><p class="panel-title">Churn Drivers &amp; Model Explainability</p>'
            '<p class="panel-desc">Explore key behavioral drivers in the Telco reference dataset and inspect the Random Forest feature importances.</p></div>',
            unsafe_allow_html=True,
        )
        i1, i2 = st.columns(2, gap="large")
        with i1:
            with st.container(border=True):
                contract_churn = (
                    df_ref.groupby("Contract")["Churn"]
                    .apply(lambda s: (s == "Yes").mean() * 100)
                    .reset_index(name="Churn Rate (%)")
                    .sort_values("Churn Rate (%)", ascending=False)
                )
                fig_c = px.bar(
                    contract_churn, x="Contract", y="Churn Rate (%)",
                    color="Contract", title="Churn Rate by Contract Type",
                    text_auto=".1f",
                    color_discrete_sequence=["#dc2626", "#f59e0b", "#059669"],
                )
                style_plot(fig_c, height=340, showlegend=False)
                st.plotly_chart(fig_c, use_container_width=True)

        with i2:
            with st.container(border=True):
                if hasattr(model, "feature_importances_"):
                    fi = pd.DataFrame(
                        {"Feature": feature_columns, "Importance": model.feature_importances_}
                    ).sort_values("Importance", ascending=True).tail(10)
                    fig_fi = px.bar(
                        fi, x="Importance", y="Feature", orientation="h",
                        title="Top 10 Random Forest Feature Importances",
                        color="Importance", color_continuous_scale="Teal",
                    )
                    style_plot(fig_fi, height=340, showlegend=False)
                    fig_fi.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(fig_fi, use_container_width=True)

        if "MonthlyCharges" in df_ref.columns and "tenure" in df_ref.columns:
            i3, i4 = st.columns(2, gap="large")
            with i3:
                with st.container(border=True):
                    fig_ten = px.histogram(
                        df_ref, x="tenure", color="Churn", nbins=24, barmode="overlay",
                        title="Tenure Distribution by Churn Status",
                        color_discrete_map={"Yes": "#dc2626", "No": "#0e7490"},
                        opacity=0.72,
                    )
                    style_plot(fig_ten, height=310)
                    st.plotly_chart(fig_ten, use_container_width=True)
            with i4:
                with st.container(border=True):
                    fig_mc = px.box(
                        df_ref, x="Churn", y="MonthlyCharges", color="Churn",
                        title="Monthly Charges Spread by Churn Status",
                        color_discrete_map={"Yes": "#dc2626", "No": "#0e7490"},
                    )
                    style_plot(fig_mc, height=310, showlegend=False)
                    st.plotly_chart(fig_mc, use_container_width=True)

    st.markdown(
        """
        <div class="app-footer">
            <span><b>Telecom Churn Shield</b> • Project Based Learning - I (24CFT0202)</span>
            <span>Pranay Oberoi • Roll No: 2410998563 • Section: 5B • CSE–AIFT</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
