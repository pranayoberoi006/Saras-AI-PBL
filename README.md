# Saras AI Engineering Program — PBL Portfolio

**Building the Next Generation of AI Engineers**  
*Cloud • Machine Learning • Agentic AI • Data Engineering*

- **Name:** Pranay Oberoi (`pranay.oberoi01@sarasai.org`)
- **Roll No:** `2410998563`
- **Section:** `5B`
- **Department:** Computer Science and Engineering — Specialization in Artificial Intelligence and Future Technologies (AIFT)
- **Batch:** `2024–2028`
- **Program:** Saras AI Engineering Program (PBL External Evaluation)
- **Repository:** [https://github.com/pranayoberoi006/Saras-AI-PBL](https://github.com/pranayoberoi006/Saras-AI-PBL)

---

## Portfolio Projects

| Module | Project Title | Core Technologies | Deployment / Entry Point |
|---|---|---|---|
| [`01-Build-AI-with-AWS`](01-Build-AI-with-AWS/) | **FinSight AWS Robo-Advisor** | AWS S3, Lambda, DynamoDB, API Gateway, Lex, Bedrock, Logistic Regression | `Week4_Model_Training.ipynb` & `lambda_function.py` (+ QA Labs Proof) |
| [`02-Predict-with-Machine-Learning`](02-Predict-with-Machine-Learning/) | **Telecom Churn Shield — ML Predictor** | Python, Scikit-learn, Random Forest, FastAPI, Streamlit, Plotly | `02-Predict-with-Machine-Learning/streamlit_app.py` (Streamlit Cloud ready) |
| [`03-Automate-with-GenAI-Agents`](03-Automate-with-GenAI-Agents/) | **AetherLens AI Studio** | Streamlit, PIL, Local Vectorizer, Semantic Search, PydanticAI + OpenRouter | `03-Automate-with-GenAI-Agents/app.py` (Streamlit Cloud ready, zero API keys) |
| [`04-Data-Pipelines-Databricks-Airflow`](04-Data-Pipelines-Databricks-Airflow/) | **GeoPulse Quake–Weather Analytics** | USGS API, Open-Meteo, SQLite Star Schema, Databricks Delta, Streamlit, Plotly | `04-Data-Pipelines-Databricks-Airflow/dashboard.py` (Streamlit Cloud ready) |

---

## Module Highlights

### 1. [FinSight AWS Robo-Advisor](01-Build-AI-with-AWS/)
- Serverless ML-driven trading signal and advisory system on AWS with plain-English **Amazon Bedrock** explanations and **Amazon Lex** fulfillment.
- Exports lightweight Logistic Regression coefficients (`model_params.json`) for pure-Python AWS Lambda inference avoiding 250 MB layer limits.
- Includes verified QA Platform AWS Sandbox completion proof (`Screenshot 2026-12-24 205003.png`) and backtest plots (`plots/`).

### 2. [Telecom Churn Shield — ML Predictor](02-Predict-with-Machine-Learning/)
- Complete ML engineering pipeline (`api/`, `batch/`, `data/`, `model/`, `monitoring/`, `docs/`).
- Standalone Streamlit web app (`streamlit_app.py`) loading `model/churn_model.pkl` and `model/feature_columns.json` directly via relative paths — single-customer predictor, batch CSV scoring, and feature-importance insights.

### 3. [AetherLens AI Studio](03-Automate-with-GenAI-Agents/)
- Standalone AI-powered image search and non-destructive darkroom editing studio (`app.py`, `backend/`, `frontend/`, `assets/`, `data/`, `tests/`).
- Runs **100% standalone on Streamlit Cloud** using its deterministic local vectorizer and PIL filters without paid API keys.
- Preserves [`notebooks/Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb`](03-Automate-with-GenAI-Agents/notebooks/Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb) (OpenRouter / PydanticAI ReAct agent).

### 4. [GeoPulse Quake–Weather Analytics](04-Data-Pipelines-Databricks-Airflow/)
- End-to-end data pipeline combining **USGS Earthquake** feeds and **Open-Meteo Weather-at-Epicenter** observations into a 3NF → Star Schema warehouse (`src/`, `sql/`, `resources/`, `landing_zone/`, `docs/`, `tests/`).
- Interactive Streamlit dashboard (`dashboard.py`) that auto-builds `data/quake.db` if absent and visualizes KPIs, magnitude distribution, weather metrics, global epicenter map, and Star Schema explorer.

---

## Local Verification

```bash
# Module 2: Telecom Churn Shield
streamlit run 02-Predict-with-Machine-Learning/streamlit_app.py

# Module 3: AetherLens AI Studio
streamlit run 03-Automate-with-GenAI-Agents/app.py

# Module 4: GeoPulse Quake–Weather Analytics
streamlit run 04-Data-Pipelines-Databricks-Airflow/dashboard.py
```
