# 02 — Predict with Machine Learning (Customer Churn Prediction API)

Summary and reproducible ML workflow extracted from [`1786943896-CUSTOMER_CHURN_PREDICTION_API.pdf`](1786943896-CUSTOMER_CHURN_PREDICTION_API.pdf).

**Author:** Pranay Oberoi  
**Original GitHub Repository:** [pranayoberoi006/Customer-Churn-API](https://github.com/pranayoberoi006/Customer-Churn-API)  
**Assignment:** Saras Assignment — Machine Learning & API Development Project

---

## Problem Statement

Given a customer's demographic, service, contract, billing, and account information, predict whether the customer is likely to churn.

The system produces two outputs:
1. **Churn Probability** — estimated likelihood of churn (`0.0` to `1.0`).
2. **Churn Prediction** — binary classification (`"Yes"` or `"No"`).

## Dataset & Preprocessing

- **Dataset referenced in PDF:** `gold_churn_data.csv` (Telco customer churn schema).
- **Preprocessing steps:**
  1. Remove identifier column `customerID`.
  2. Convert `TotalCharges` to numeric format (coercing invalid/blank strings to `NaN`).
  3. Encode target `Churn`: `Yes → 1`, `No → 0`.
  4. Impute missing numerical features using **mean imputation** (`SimpleImputer(strategy="mean")`).
  5. Encode categorical features with **One-Hot Encoding** (`OneHotEncoder(handle_unknown="ignore")`).
  6. Persist the fitted preprocessing transformer as `transformer.pkl` using `joblib`.

## Model & Hyperparameters

- **Algorithm:** `RandomForestClassifier` (scikit-learn)
- **Configuration (from PDF):**
  - `n_estimators`: `300`
  - `max_depth`: `8`
  - `min_samples_leaf`: `5`
  - `class_weight`: `"balanced"`
  - `random_state`: `42`
  - `n_jobs`: `-1` (parallel processing enabled)
- **Evaluation Metrics:**
  - **ROC-AUC** (`roc_auc_score`)
  - **Classification Report** (precision, recall, F1-score, support)

## Solution & API Architecture (Documented in PDF)

```text
Customer Data → Data Preprocessing → Feature Transformation (transformer.pkl)
              → Random Forest Classifier (model.pkl)
              → Churn Probability & Prediction → Flask REST API
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Browser UI for manual single-customer prediction |
| `/health` | `GET` | Service health check (`{"status": "ok"}`) |
| `/predict` | `POST` | Accepts JSON `{"customer": {...}}` and returns `churn_probability` & `churn_prediction` |

The original repository also includes `batch.py --input test_data/all_customers.csv` for bulk CSV scoring and execution logging (`logs/batch_log.txt`).

---

## Reproducing the ML Workflow

[`churn_ml_workflow.py`](churn_ml_workflow.py) reproduces the complete preprocessing, training, evaluation, serialization, and batch-scoring workflow. If `gold_churn_data.csv` is not present locally, it automatically generates a realistic synthetic dataset matching the PDF schema.

```bash
pip install -r requirements.txt
python churn_ml_workflow.py
```

Outputs generated in `artifacts/`:
- `model.pkl` — serialized Random Forest classifier
- `transformer.pkl` — serialized `ColumnTransformer`
- `metrics.json` — ROC-AUC, classification report, and run metadata
- `batch_predictions.csv` — scored test-split predictions
