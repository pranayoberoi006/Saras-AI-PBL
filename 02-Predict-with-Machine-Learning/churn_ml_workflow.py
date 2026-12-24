"""
Customer Churn Prediction — Reproducible ML Workflow
====================================================
Reproduces the machine-learning workflow documented in:
    1786943896-CUSTOMER_CHURN_PREDICTION_API.pdf
    Repository: https://github.com/pranayoberoi006/Customer-Churn-API

Workflow:
    1. Load `gold_churn_data.csv` if available, otherwise generate a realistic
       synthetic Telco-style dataset with the same schema.
    2. Drop `customerID`, coerce `TotalCharges` to numeric, map `Churn` Yes/No -> 1/0.
    3. Build a scikit-learn `ColumnTransformer`:
       - Numerical features: `SimpleImputer(strategy="mean")`
       - Categorical features: `OneHotEncoder(handle_unknown="ignore")`
    4. Stratified train/test split (80/20, random_state=42).
    5. Fit `RandomForestClassifier(n_estimators=300, max_depth=8,
       min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1)`.
    6. Evaluate with ROC-AUC and Classification Report.
    7. Serialize `transformer.pkl` and `model.pkl` via `joblib` and save
       `metrics.json` + sample `batch_predictions.csv` in `artifacts/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def generate_synthetic_churn_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Create a realistic Telco-style churn dataset matching the PDF schema."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, size=n_rows)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.24, 0.21],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_rows,
        p=[0.44, 0.34, 0.22],
    )
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    monthly_charges = np.where(
        internet_service == "Fiber optic",
        rng.normal(90, 14, n_rows),
        np.where(internet_service == "DSL", rng.normal(55, 10, n_rows), rng.normal(22, 4, n_rows)),
    )
    monthly_charges = np.round(np.clip(monthly_charges, 18.0, 125.0), 2)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 15, n_rows), 2)
    total_charges = np.clip(total_charges, 0.0, None)

    # Inject a small number of blank strings in TotalCharges to mirror real Telco data
    total_charges_str = total_charges.astype(str)
    missing_idx = rng.choice(n_rows, size=max(5, n_rows // 100), replace=False)
    total_charges_str[missing_idx] = " "

    senior_citizen = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows)
    dependents = rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70])
    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    online_security = rng.choice(["Yes", "No", "No internet service"], size=n_rows, p=[0.28, 0.50, 0.22])
    tech_support = rng.choice(["Yes", "No", "No internet service"], size=n_rows, p=[0.29, 0.49, 0.22])
    paperless_billing = rng.choice(["Yes", "No"], size=n_rows, p=[0.59, 0.41])

    # Realistic latent churn probability
    logit = (
        -0.4
        + 1.35 * (contract == "Month-to-month")
        - 0.95 * (contract == "Two year")
        + 0.65 * (internet_service == "Fiber optic")
        + 0.45 * (payment_method == "Electronic check")
        + 0.40 * (senior_citizen == 1)
        + 0.35 * (tech_support == "No")
        + 0.30 * (online_security == "No")
        - 0.032 * tenure
        + 0.012 * (monthly_charges - 60.0)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(1, n_rows + 1)],
            "gender": rng.choice(["Male", "Female"], size=n_rows),
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "TechSupport": tech_support,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_str,
            "Churn": churn,
        }
    )


def preprocess_and_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer, pd.Series]:
    """Apply the PDF preprocessing specification and split into train/test."""
    customer_ids = df["customerID"].copy() if "customerID" in df.columns else pd.Series(range(len(df)))
    work = df.drop(columns=["customerID"], errors="ignore").copy()

    if "TotalCharges" in work.columns:
        work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce")

    y = work["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Target column 'Churn' must contain only 'Yes' and 'No' values.")
    X = work.drop(columns=["Churn"])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="mean"))]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, transformer, customer_ids.loc[X_test.index]


def train_and_evaluate(data_path: Path | None = None) -> Dict[str, object]:
    """Train the Random Forest model, evaluate metrics, and save artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if data_path and data_path.exists():
        df = pd.read_csv(data_path)
        data_source = str(data_path)
    else:
        df = generate_synthetic_churn_data()
        data_source = "synthetic_telco_churn (2000 rows, matching PDF schema)"

    X_train, X_test, y_train, y_test, transformer, test_ids = preprocess_and_split(df)

    X_train_t = transformer.fit_transform(X_train)
    X_test_t = transformer.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_t, y_train)

    y_prob = model.predict_proba(X_test_t)[:, 1]
    y_pred = model.predict(X_test_t)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    report = classification_report(
        y_test, y_pred, target_names=["No", "Yes"], output_dict=True
    )

    # Save serialized artifacts
    joblib.dump(transformer, ARTIFACTS_DIR / "transformer.pkl")
    joblib.dump(model, ARTIFACTS_DIR / "model.pkl")

    metrics = {
        "data_source": data_source,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(df["Churn"].eq("Yes").mean()), 4),
        "model": "RandomForestClassifier",
        "hyperparameters": {
            "n_estimators": 300,
            "max_depth": 8,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "random_state": 42,
        },
        "roc_auc": round(roc_auc, 4),
        "classification_report": report,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # Save batch-style scored predictions for the test split
    batch_df = pd.DataFrame(
        {
            "customerID": test_ids.values,
            "churn_probability": np.round(y_prob, 4),
            "churn_prediction": np.where(y_pred == 1, "Yes", "No"),
            "actual_churn": np.where(y_test.values == 1, "Yes", "No"),
            "status": "ok",
        }
    )
    batch_df.to_csv(ARTIFACTS_DIR / "batch_predictions.csv", index=False)

    print(f"Data source : {data_source}")
    print(f"Rows        : {len(df)} (train={len(X_train)}, test={len(X_test)})")
    print(f"ROC-AUC     : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))
    print(f"Artifacts saved to: {ARTIFACTS_DIR}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer Churn Prediction ML Workflow")
    parser.add_argument(
        "--data",
        type=Path,
        default=BASE_DIR / "gold_churn_data.csv",
        help="Path to gold_churn_data.csv (falls back to synthetic data if missing).",
    )
    args = parser.parse_args()
    train_and_evaluate(args.data)


if __name__ == "__main__":
    main()
