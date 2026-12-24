# 04 — Data Pipelines (Databricks & Airflow): Real-Time Data Intelligence Platform

An end-to-end **Medallion Architecture** data pipeline (`Bronze → Silver → Gold`) that pulls live market data from a public REST API, persists raw JSON, cleans and enriches records with **Pandas**, loads a **Star Schema** in **SQLite** (simulating a Databricks Lakehouse warehouse), outputs analytical tables/CSVs, and defines an **Apache Airflow DAG** for hourly orchestration.

---

## Architecture

```mermaid
flowchart LR
    API["CoinGecko Public API\n(Live Market Data)"] --> B["Bronze Layer\ndata/raw/*.json"]
    B --> S["Silver Layer\nPandas Clean & Enrich\ndata/silver/*.csv"]
    S --> G["Gold Layer\nSQLite Star Schema\ndata/warehouse.db"]
    G --> M["Analytical Marts\ndata/analytics/*.csv"]
    G --> DQ["Data Quality Checks\nRow Counts & Integrity"]
```

### Star Schema (`data/warehouse.db`)

| Table | Type | Key Columns |
|---|---|---|
| `dim_asset` | Dimension | `asset_id` (PK), `symbol`, `name`, `first_seen_at` |
| `dim_date` | Dimension | `date_key` (PK, `YYYYMMDDHH`), `full_date`, `year`, `month`, `day`, `hour`, `day_of_week` |
| `fact_market_snapshot` | Fact | `snapshot_id` (PK), `asset_id` (FK), `date_key` (FK), `current_price_usd`, `market_cap_usd`, `total_volume_usd`, `price_change_pct_24h`, `high_24h_usd`, `low_24h_usd`, `market_cap_rank`, `intraday_range_pct`, `liquidity_ratio`, `momentum_tier`, `ingested_at` |

### Analytical Marts (SQLite + CSV)

- `mart_market_overview` (`data/analytics/mart_market_overview.csv`) — latest market cap, 24h volume, average change, top gainer/loser.
- `mart_asset_performance` (`data/analytics/mart_asset_performance.csv`) — ranked assets with intraday volatility spread, liquidity ratio (`volume / market_cap`), and momentum tier (`Bearish`, `Neutral`, `Bullish`).
- `mart_daily_summary` (`data/analytics/mart_daily_summary.csv`) — daily roll-ups of distinct assets, snapshot counts, and average volatility.

---

## Files

| File | Description |
|---|---|
| [`pipeline.py`](pipeline.py) | Standalone runnable ETL pipeline (Extract → Transform → Star Schema Load → Marts → DQ checks). Includes automatic offline fallback if the API is rate-limited. |
| [`airflow_dag.py`](airflow_dag.py) | Apache Airflow DAG (`realtime_data_intelligence_platform`) orchestrating all 5 tasks hourly via XCom. |
| [`requirements.txt`](requirements.txt) | Core Python dependencies (plus optional `pyspark` and `apache-airflow`). |

---

## Quick Start

### Run Locally (Python + Pandas + SQLite)
```bash
pip install -r requirements.txt
python pipeline.py
```

### Deploy with Apache Airflow
1. Copy `airflow_dag.py` and `pipeline.py` into `$AIRFLOW_HOME/dags/`.
2. Start Airflow (`airflow standalone`) and enable `realtime_data_intelligence_platform`.
3. Task flow:
   ```text
   extract_live_api >> transform_to_silver >> load_star_schema >> build_analytical_marts >> run_data_quality_checks
   ```
