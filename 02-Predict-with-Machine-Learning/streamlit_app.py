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
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0e7490 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
    }
    .hero-card h1 { margin: 0; font-size: 2rem; color: #ffffff; }
    .hero-card p { margin: 0.35rem 0 0 0; color: #cbd5e1; font-size: 0.98rem; }
    .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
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
            # Verify loaded estimator can execute safely on the current sklearn runtime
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


def main():
    model, feature_columns = load_artifacts()
    df_ref = load_reference_data()
    scalers = compute_robust_scalers(df_ref)

    st.markdown(
        """
        <div class="hero-card">
            <h1>🛡️ Telecom Churn Shield — ML Predictor</h1>
            <p>End-to-end Random Forest churn risk scoring • Built by <b>Pranay Oberoi</b> (Roll No: 2410998563 | Sec 5B | CSE–AIFT)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("About This App")
        st.write(
            "Loads `model/churn_model.pkl` and `model/feature_columns.json` directly "
            "using relative paths for seamless Streamlit Community Cloud deployment."
        )
        st.divider()
        st.metric("Reference Dataset", f"{len(df_ref):,} customers")
        churn_rate = (df_ref["Churn"] == "Yes").mean() * 100
        st.metric("Baseline Churn Rate", f"{churn_rate:.1f}%")
        st.metric("Model Features", f"{len(feature_columns)}")
        st.divider()
        threshold = st.slider("Classification Threshold", 0.10, 0.90, 0.50, 0.05)

    tab_single, tab_batch, tab_insights = st.tabs(
        ["🎯 Single Customer Predictor", "📂 Batch CSV Scoring", "📊 Dataset & Model Insights"]
    )

    with tab_single:
        col1, col2 = st.columns([1.05, 1.0])
        with col1:
            st.subheader("Customer Profile")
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
                num_addons = st.slider("Add-on Services (Security, Backup, Tech Support, etc.)", 0, 6, 1)

        with col2:
            st.subheader("Prediction Result")
            X_row = encode_customer_row(
                senior, tenure, monthly_charges, total_charges,
                internet_service, num_addons, contract, payment_method,
                scalers, feature_columns,
            )
            prob = float(model.predict_proba(X_row)[0][1])
            pred = "CHURN" if prob >= threshold else "RETAIN"

            if prob >= 0.70:
                badge_bg, badge_fg, risk_label = "#fee2e2", "#991b1b", "HIGH CHURN RISK"
                action = "Prioritize proactive retention offer (contract upgrade discount + dedicated support)."
            elif prob >= threshold:
                badge_bg, badge_fg, risk_label = "#fef3c7", "#92400e", "MODERATE CHURN RISK"
                action = "Enroll customer in loyalty outreach and recommend bundled add-on services."
            else:
                badge_bg, badge_fg, risk_label = "#d1fae5", "#065f46", "LOW CHURN RISK"
                action = "Account looks healthy. Maintain standard engagement and satisfaction check-ins."

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "font": {"size": 36}},
                    title={"text": "Churn Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#0e7490"},
                        "steps": [
                            {"range": [0, threshold * 100], "color": "#d1fae5"},
                            {"range": [threshold * 100, 70], "color": "#fef3c7"},
                            {"range": [70, 100], "color": "#fee2e2"},
                        ],
                        "threshold": {
                            "line": {"color": "#0f172a", "width": 3},
                            "thickness": 0.75,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            gauge.update_layout(height=270, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(gauge, use_container_width=True)

            st.markdown(
                f"<span class='risk-badge' style='background:{badge_bg}; color:{badge_fg};'>"
                f"{pred} • {risk_label}</span>",
                unsafe_allow_html=True,
            )
            st.info(f"**Recommended Action:** {action}")

    with tab_batch:
        st.subheader("Batch Customer Scoring")
        st.write(
            "Upload a CSV containing the gold-layer feature columns (or click **Score Sample 100 Customers** "
            "using the built-in dataset)."
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif st.button("Score Sample 100 Customers"):
            batch_df = df_ref.sample(100, random_state=42).copy()
        else:
            batch_df = None

        if batch_df is not None:
            missing_raw = [c for c in ["SeniorCitizen", "tenure_robust", "MonthlyCharges_robust", "TotalCharges_robust", "InternetService_ordinal", "avg_monthly_spend", "contract_length_months", "num_addon_services", "Contract", "PaymentMethod"] if c not in batch_df.columns]
            if missing_raw:
                st.error(f"Uploaded CSV is missing required columns: {missing_raw}")
            else:
                X_b = pd.get_dummies(
                    batch_df[
                        [
                            "SeniorCitizen", "tenure_robust", "MonthlyCharges_robust", "TotalCharges_robust",
                            "InternetService_ordinal", "avg_monthly_spend", "contract_length_months",
                            "num_addon_services", "Contract", "PaymentMethod",
                        ]
                    ],
                    columns=["Contract", "PaymentMethod"],
                    drop_first=True,
                ).reindex(columns=feature_columns, fill_value=0)
                probs = model.predict_proba(X_b)[:, 1]
                out = batch_df.copy()
                out["churn_probability"] = probs.round(4)
                out["churn_prediction"] = ["Yes" if p >= threshold else "No" for p in probs]

                m1, m2, m3 = st.columns(3)
                m1.metric("Customers Scored", len(out))
                m2.metric("Predicted Churners", int((out["churn_prediction"] == "Yes").sum()))
                m3.metric("Avg Churn Probability", f"{probs.mean()*100:.1f}%")

                st.dataframe(out.head(25), use_container_width=True)
                st.download_button(
                    "⬇️ Download Scored CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="telecom_churn_shield_scored.csv",
                    mime="text/csv",
                )

    with tab_insights:
        st.subheader("Churn Drivers & Feature Importance")
        i1, i2 = st.columns(2)
        with i1:
            contract_churn = (
                df_ref.groupby("Contract")["Churn"]
                .apply(lambda s: (s == "Yes").mean() * 100)
                .reset_index(name="Churn Rate (%)")
            )
            fig_c = px.bar(
                contract_churn, x="Contract", y="Churn Rate (%)",
                color="Contract", title="Churn Rate by Contract Type",
                text_auto=".1f",
            )
            fig_c.update_layout(showlegend=False, height=340)
            st.plotly_chart(fig_c, use_container_width=True)

        with i2:
            if hasattr(model, "feature_importances_"):
                fi = pd.DataFrame(
                    {"Feature": feature_columns, "Importance": model.feature_importances_}
                ).sort_values("Importance", ascending=True).tail(10)
                fig_fi = px.bar(
                    fi, x="Importance", y="Feature", orientation="h",
                    title="Top 10 Random Forest Feature Importances",
                    color="Importance", color_continuous_scale="Teal",
                )
                fig_fi.update_layout(height=340, coloraxis_showscale=False)
                st.plotly_chart(fig_fi, use_container_width=True)


if __name__ == "__main__":
    main()
