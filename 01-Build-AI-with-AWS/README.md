# FinSight AWS Robo-Advisor

**Module 01 — Build AI with AWS**  
**Author:** Pranay Oberoi (`pranay.oberoi01@sarasai.org`)  
**Roll No:** `2410998563` | **Section:** `5B` | **Department:** CSE — Specialization in AI & Future Technologies (AIFT)  
**Program:** Saras AI Engineering Program (PBL External Evaluation)

---

## Overview

**FinSight AWS Robo-Advisor** is a serverless, machine-learning-driven trading signal and portfolio advisory system built on AWS. It combines trained market-signal modeling with a generative AI explanation layer (**Amazon Bedrock**) and a conversational chatbot interface (**Amazon Lex**), delivering plain-English `BUY` / `HOLD-SELL` recommendations backed by historical market data.

---

## QA Platform AWS Sandbox Completion Proof

![AWS QA Labs Completion Screenshot](Screenshot%202026-12-24%20205003.png)

| # | Lab Title | Type | Status |
|---|---|---|---|
| 1 | Automate Image Labeling with Amazon Rekognition | Hands-on Lab | **Passed** |
| 2 | Employing Generative AI for Development With Amazon Bedrock | Hands-on Lab | **Passed** |
| 3 | AWS Data Analytics Processing Challenge | Lab Challenge | **Passed** |
| 4 | Amazon Elastic Compute Cloud (EC2) Auto Scaling Challenge | Lab Challenge | **Passed** |

---

## Architecture

```text
Market Data (Yahoo Finance / OHLCV)
   → Amazon S3 (raw_ohlcv_top50.csv)
   → Model Training (Week4_Model_Training.ipynb)
   → Amazon S3 (model_params.json)
   → AWS Lambda (lambda_function.py — Inference + Bedrock Explanation)
   → Amazon DynamoDB (RoboAdvisorRecommendations)
   → Amazon API Gateway / Amazon Lex (Conversational Bot)
```

### AWS Services Used

| Service | Role |
|---|---|
| **Amazon S3** | Stores raw historical OHLCV data and exported model parameters (`model_params.json`) |
| **AWS Lambda** | Runs lightweight pure-Python inference and serves as Lex fulfillment |
| **Amazon API Gateway** | Exposes the Lambda inference function as a REST endpoint |
| **Amazon DynamoDB** | Persists live trading signals and natural-language explanations |
| **Amazon Lex** | Conversational interface (`GetRecommendation` intent with `Ticker` slot) |
| **Amazon Bedrock** | Generates concise, investor-friendly trade explanations with risk disclaimers |

---

## Key Design Decision

Rather than packaging full `scikit-learn` / `numpy` / `scipy` binaries inside AWS Lambda (risking the 250 MB package limit and slow cold starts), the trained **Logistic Regression** coefficients are exported to a compact JSON file (`model_params.json`). `lambda_function.py` computes predictions directly in pure Python with minimal latency and zero heavy dependencies.

---

## Folder Contents

| Path | Description |
|---|---|
| [`Week4_Model_Training.ipynb`](Week4_Model_Training.ipynb) | Data ingestion, feature engineering (returns, SMA-10/30, volatility, momentum), Logistic Regression vs. Random Forest comparison, backtest, and JSON export. |
| [`lambda_function.py`](lambda_function.py) | AWS Lambda handler for pure-Python inference, DynamoDB persistence, and Amazon Bedrock natural-language explanation (with template fallback). |
| [`model_params.json`](model_params.json) | Exported Logistic Regression coefficients ready for S3 upload. |
| [`raw_ohlcv_top50.csv`](raw_ohlcv_top50.csv) | Historical OHLCV market dataset for the top 50 companies by market cap. |
| [`plots/`](plots/) | Cumulative return comparison, Lambda test output, and generative chatbot test screenshots. |
| [`Screenshot 2026-12-24 205003.png`](Screenshot%202026-12-24%20205003.png) | Verified QA Platform AWS Sandbox lab completion proof. |

---

## How to Reproduce

1. Run `Week4_Model_Training.ipynb` top-to-bottom to regenerate features, compare models, run backtests, and export `model_params.json`.
2. Upload `raw_ohlcv_top50.csv` and `model_params.json` to your S3 bucket.
3. Deploy `lambda_function.py` to AWS Lambda (Python 3.11+ runtime) with environment variables `MODEL_BUCKET`, `MODEL_KEY`, `TABLE_NAME`, `BEDROCK_MODEL_ID`, and optional `RESOURCE_REGION`.
4. Create DynamoDB table `RoboAdvisorRecommendations` with partition key `ticker`.
5. Attach an API Gateway trigger and configure an Amazon Lex bot (`Ticker` slot) pointing to the fulfillment Lambda.
