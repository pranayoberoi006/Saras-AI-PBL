# Telecom Churn Shield — ML Predictor

**Module 02 — Predict with Machine Learning**  
**Author:** Pranay Oberoi (`pranay.oberoi01@sarasai.org`)  
**Roll No:** `2410998563` | **Section:** `5B` | **Department:** CSE — Specialization in AI & Future Technologies (AIFT)  
**Program:** Saras AI Engineering Program (PBL External Evaluation)

---

## Overview

**Telecom Churn Shield** is an end-to-end customer churn prediction system combining a trained **Random Forest Classifier**, robust feature engineering, batch scoring, drift/performance monitoring, a **FastAPI** backend (`api/main.py`), and a standalone **Streamlit Community Cloud** web application (`streamlit_app.py`).

The Streamlit app loads `model/churn_model.pkl` and `model/feature_columns.json` directly via relative paths (`Path(__file__).resolve().parent`) so it deploys cleanly without requiring a separate API server.

---

## Quick Start (Streamlit Cloud / Local)

```bash
cd 02-Predict-with-Machine-Learning
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Streamlit Community Cloud Settings
- **Main file path:** `02-Predict-with-Machine-Learning/streamlit_app.py`
- **Dependencies:** `02-Predict-with-Machine-Learning/requirements.txt`

---

## Folder Structure

| Path | Description |
|---|---|
| [`streamlit_app.py`](streamlit_app.py) | Standalone Streamlit web app (Single Customer Predictor, Batch CSV Scoring, Feature Importance Insights). |
| [`api/`](api/) | FastAPI REST service for programmatic real-time inference. |
| [`batch/`](batch/) | Bulk CSV scoring pipeline (`batch_score.py`). |
| [`data/`](data/) | Gold-layer churn dataset (`customer_churn_gold.csv`, 7,043 customer rows). |
| [`model/`](model/) | Training script (`train_model.py`), serialized model (`churn_model.pkl`), and `feature_columns.json`. |
| [`monitoring/`](monitoring/) | Monitoring script and prediction logs. |
| [`docs/`](docs/) | Model maintenance plan (`MAINTENANCE_PLAN.md`). |
| [`requirements.txt`](requirements.txt) | Python dependencies including `streamlit` and `plotly`. |

---

## Features

- **Single Customer Predictor:** Interactive sliders/inputs for demographics, contract, tenure, billing, internet service, and add-on services with a real-time churn probability gauge and recommended retention action.
- **Batch CSV Scoring:** Upload a customer CSV or score a 100-row sample directly from the built-in dataset with downloadable results.
- **Model Insights:** Churn rate breakdown by contract type and top 10 Random Forest feature importances.
