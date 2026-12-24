# Saras AI Institute — Project-Based Learning (PBL) Portfolio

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

## Portfolio Overview

This repository consolidates four hands-on engineering modules completed during the 10-month Saras AI Institute PBL curriculum, spanning cloud AI services, end-to-end machine learning deployment, agentic AI workflows, and real-time data engineering pipelines.

| Module | Domain | Core Technologies | Key Verified Outcome |
|---|---|---|---|
| [`01-Build-AI-with-AWS`](01-Build-AI-with-AWS/) | Cloud AI & Infrastructure | AWS (`boto3`), Rekognition, Bedrock, Glue, Athena, S3, EC2 Auto Scaling | 4/4 QA Platform labs **Passed** + 4 dry-run-ready reference scripts |
| [`02-Predict-with-Machine-Learning`](02-Predict-with-Machine-Learning/) | Applied ML & REST APIs | Python, Scikit-learn, Pandas, Joblib, Flask | Random Forest Churn model: **ROC-AUC `0.7814`**, accuracy `0.72` (2,000 rows) |
| [`03-Automate-with-GenAI-Agents`](03-Automate-with-GenAI-Agents/) | Agentic AI & Multimodal Search | PydanticAI, OpenRouter (`gpt-4o-mini`), DuckDuckGo, BeautifulSoup, Lightbench | ReAct research agent (5 custom tools) + Lightbench AI Image Editor |
| [`04-Data-Pipelines-Databricks-Airflow`](04-Data-Pipelines-Databricks-Airflow/) | Data Engineering & Orchestration | Python, Pandas, SQLite Star Schema, CoinGecko API, Apache Airflow | **25 live API records** → Bronze/Silver/Gold → 3 Mart CSVs; DQ checks **passed** |

---

## Architecture at a Glance

```text
┌──────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
│  01. Build AI        │   │  02. Predict with ML │   │  03. Automate with   │   │  04. Data Pipelines  │
│      with AWS        │   │                      │   │      GenAI & Agents  │   │  Databricks/Airflow  │
├──────────────────────┤   ├──────────────────────┤   ├──────────────────────┤   ├──────────────────────┤
│ • Rekognition Labels │   │ • Telco Churn Schema │   │ • PydanticAI +       │   │ • CoinGecko Live API │
│ • Bedrock Converse   │   │ • Mean Impute + OHE  │   │   OpenRouter ReAct   │   │ • Bronze Raw JSON    │
│ • Glue + Athena SQL  │   │ • RandomForest (300) │   │ • 5 Web/Log Tools    │   │ • Silver Pandas ETL  │
│ • EC2 Auto Scaling   │   │ • Flask REST + Batch │   │ • Lightbench Search  │   │ • Gold Star Schema   │
└──────────────────────┘   └──────────────────────┘   └──────────────────────┘   └──────────────────────┘
```

---

## Module Highlights

### 1. [01-Build-AI-with-AWS](01-Build-AI-with-AWS/)
- Completion proof embedded from the QA Platform (`Screenshot 2026-12-24 205003.png`).
- Four modular `boto3` reference scripts with type hints, error handling, and `--dry-run` mode:
  - `01_rekognition_image_labeling.py`
  - `02_bedrock_genai_dev.py`
  - `03_data_analytics_pipeline.py`
  - `04_ec2_auto_scaling.py`

### 2. [02-Predict-with-Machine-Learning](02-Predict-with-Machine-Learning/)
- Reproducible ML workflow (`churn_ml_workflow.py`) matching the Customer Churn Prediction API specification (`1786943896-CUSTOMER_CHURN_PREDICTION_API.pdf`).
- Original API repository: [pranayoberoi006/Customer-Churn-API](https://github.com/pranayoberoi006/Customer-Churn-API)
- Serialized artifacts saved under `02-Predict-with-Machine-Learning/artifacts/`: `model.pkl`, `transformer.pkl`, `metrics.json`, `batch_predictions.csv`.

### 3. [03-Automate-with-GenAI-Agents](03-Automate-with-GenAI-Agents/)
- **Source-Cited Web Research Agent** (`Copy_of_Module5_Graded_Assignment_OpenRouter.ipynb`): ReAct-style agent built on PydanticAI and OpenRouter (`openai/gpt-4o-mini`) with 5 custom tools (`ddg_search`, `wiki_summary`, `fetch_page_clean`, `select_top_urls`, `save_logs`) for multi-turn research briefs and structured artifact output.
- **Lightbench AI Image Editor** (`ai-image-editor/`): Natural-language image search (Caption → Embed → Vector Store → Retrieve), editing, and non-destructive version history.

### 4. [04-Data-Pipelines-Databricks-Airflow](04-Data-Pipelines-Databricks-Airflow/)
- End-to-end **Real-Time Data Intelligence Platform** (`pipeline.py`) + hourly Apache Airflow DAG (`airflow_dag.py`).
- Live CoinGecko API ingestion → Bronze JSON → Silver Pandas enrichment → Gold SQLite Star Schema (`dim_asset`, `dim_date`, `fact_market_snapshot`) → 3 analytical marts (`mart_market_overview`, `mart_asset_performance`, `mart_daily_summary`) → automated data quality checks.

---

## Quick Verification

```bash
# Module 2: Train & evaluate Customer Churn Random Forest model
python 02-Predict-with-Machine-Learning/churn_ml_workflow.py

# Module 4: Run live Bronze -> Silver -> Gold -> Marts -> DQ pipeline
python 04-Data-Pipelines-Databricks-Airflow/pipeline.py

# Module 1: Preview any AWS reference script without credentials
python 01-Build-AI-with-AWS/01_rekognition_image_labeling.py --dry-run
python 01-Build-AI-with-AWS/02_bedrock_genai_dev.py --dry-run
```
