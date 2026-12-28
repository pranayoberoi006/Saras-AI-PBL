# GeoPulse Quake–Weather Analytics

**Module 04 — Data Pipelines (Databricks & Airflow)**  
**Author:** Pranay Oberoi (`pranay.oberoi01@sarasai.org`)  
**Roll No:** `2410998563` | **Section:** `5B` | **Department:** CSE — Specialization in AI & Future Technologies (AIFT)  
**Program:** Saras AI Engineering Program (PBL External Evaluation)

---

## Overview

**GeoPulse Quake–Weather Analytics** is an end-to-end data engineering pipeline and interactive **Streamlit** analytics dashboard that ingests live **USGS Earthquake** GeoJSON feeds and enriches every event with **Open-Meteo Weather-at-Epicenter** observations.

It supports both:
- **Local Warehouse Mode:** Raw Landing Zone → 3NF Normalized SQLite (`src/load_raw.py`) → Analytical Star Schema (`src/transform_star.py`) → Interactive Dashboard (`dashboard.py`).
- **Databricks Lakehouse Mode:** Delta Lake notebooks (`src/databricks/`) and job configuration (`resources/databricks_job.json`).

---

## Quick Start (Streamlit Cloud / Local)

```bash
cd 04-Data-Pipelines-Databricks-Airflow
pip install -r requirements.txt
streamlit run dashboard.py
```

*Note:* `dashboard.py` automatically builds `data/quake.db` from `landing_zone/` via `src/load_raw.py` and `src/transform_star.py` if the database file is not already present.

### Streamlit Community Cloud Settings
- **Main file path:** `04-Data-Pipelines-Databricks-Airflow/dashboard.py`
- **Dependencies:** `04-Data-Pipelines-Databricks-Airflow/requirements.txt`

---

## Architecture

![GeoPulse Architecture](docs/architecture.png)

### Star Schema (`data/quake.db`)

| Table | Type | Description |
|---|---|---|
| `fact_earthquake` | Fact | One row per latest-revised earthquake event with epicenter weather measurements. |
| `dim_date` | Dimension | Calendar hierarchy (`date_key`, `full_date`, year, quarter, month, day, weekend flag). |
| `dim_time_of_day` | Dimension | UTC hour (`0–23`) and `day_part` (Morning / Afternoon / Evening / Night). |
| `dim_region` | Dimension | Geographic region names extracted from USGS event metadata. |
| `dim_magnitude_class` | Dimension | Static seismic scale buckets (`Micro` → `Great`). |
| `dim_weather_condition` | Dimension | WMO weather codes mapped to human-readable descriptions and categories. |

---

## Folder Structure

| Path | Description |
|---|---|
| [`dashboard.py`](dashboard.py) | Standalone Streamlit dashboard (**GeoPulse Quake–Weather Analytics**). |
| [`src/`](src/) | Ingestion (`ingest.py`), 3NF loader (`load_raw.py`), Star Schema builder (`transform_star.py`), and Databricks notebooks (`src/databricks/`). |
| [`sql/`](sql/) | SQL DDL and transformation scripts for SQLite and Databricks. |
| [`resources/`](resources/) | Databricks job definition (`databricks_job.json`). |
| [`landing_zone/`](landing_zone/) | Sample raw USGS GeoJSON and Open-Meteo weather JSON files. |
| [`docs/`](docs/) | Architecture, 3NF ER, and Star Schema diagrams plus deduplication strategy docs. |
| [`tests/`](tests/) | Automated unit tests (`test_ingest.py`, `test_pipeline.py`). |
| [`requirements.txt`](requirements.txt) | Python dependencies including `streamlit`, `plotly`, and `pandas`. |
