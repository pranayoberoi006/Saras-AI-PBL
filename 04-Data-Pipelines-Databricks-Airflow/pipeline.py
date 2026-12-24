"""
Real-Time Data Intelligence Platform — End-to-End Pipeline
==========================================================
Medallion Architecture (Bronze → Silver → Gold) simulating a Databricks
Lakehouse locally with Python, Pandas, and SQLite:

  - Bronze (Raw)      : Pulls live market data from CoinGecko public API
                        (no API key required) and persists raw JSON to data/raw/.
  - Silver (Cleaned)  : Cleans, validates, deduplicates, and derives KPI features
                        using Pandas.
  - Gold (Star Schema): Loads `dim_asset`, `dim_date`, and `fact_market_snapshot`
                        into SQLite (`data/warehouse.db`).
  - Analytical Marts  : Materializes `mart_market_overview`,
                        `mart_asset_performance`, and `mart_daily_summary`
                        in SQLite and exports CSV reports to `data/analytics/`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SILVER_DIR = DATA_DIR / "silver"
ANALYTICS_DIR = DATA_DIR / "analytics"
DB_PATH = DATA_DIR / "warehouse.db"

COINGECKO_URL = "https://api.coingecko.com/api/v3/coins/markets"
COINGECKO_PARAMS = {
    "vs_currency": "usd",
    "order": "market_cap_desc",
    "per_page": 25,
    "page": 1,
    "sparkline": "false",
    "price_change_percentage": "24h",
}


def _ensure_dirs() -> None:
    for d in (RAW_DIR, SILVER_DIR, ANALYTICS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _fallback_sample_data() -> List[Dict[str, Any]]:
    """Deterministic fallback snapshot if the public API is unreachable/rate-limited."""
    now_iso = datetime.now(timezone.utc).isoformat()
    return [
        {"id": "bitcoin", "symbol": "btc", "name": "Bitcoin", "current_price": 94250.0, "market_cap": 1865000000000, "market_cap_rank": 1, "total_volume": 42100000000, "high_24h": 95800.0, "low_24h": 92900.0, "price_change_percentage_24h": 1.85, "last_updated": now_iso},
        {"id": "ethereum", "symbol": "eth", "name": "Ethereum", "current_price": 3420.5, "market_cap": 412000000000, "market_cap_rank": 2, "total_volume": 19800000000, "high_24h": 3490.0, "low_24h": 3340.0, "price_change_percentage_24h": 2.41, "last_updated": now_iso},
        {"id": "solana", "symbol": "sol", "name": "Solana", "current_price": 212.3, "market_cap": 101500000000, "market_cap_rank": 4, "total_volume": 6800000000, "high_24h": 218.0, "low_24h": 203.5, "price_change_percentage_24h": 4.12, "last_updated": now_iso},
        {"id": "cardano", "symbol": "ada", "name": "Cardano", "current_price": 0.96, "market_cap": 33700000000, "market_cap_rank": 9, "total_volume": 1450000000, "high_24h": 0.99, "low_24h": 0.92, "price_change_percentage_24h": -1.24, "last_updated": now_iso},
        {"id": "chainlink", "symbol": "link", "name": "Chainlink", "current_price": 24.8, "market_cap": 15600000000, "market_cap_rank": 12, "total_volume": 920000000, "high_24h": 25.4, "low_24h": 23.9, "price_change_percentage_24h": 3.05, "last_updated": now_iso},
    ]


def extract_live_api() -> Tuple[Path, str]:
    """Bronze Layer: pull live data from CoinGecko API and save raw JSON."""
    _ensure_dirs()
    ts = datetime.now(timezone.utc)
    stamp = ts.strftime("%Y%m%dT%H%M%SZ")
    raw_path = RAW_DIR / f"coingecko_markets_{stamp}.json"

    source = "coingecko_live_api"
    try:
        resp = requests.get(
            COINGECKO_URL,
            params=COINGECKO_PARAMS,
            headers={"Accept": "application/json", "User-Agent": "SarasAI-DataPlatform/1.0"},
            timeout=15,
        )
        resp.raise_for_status()
        records = resp.json()
        if not isinstance(records, list) or not records:
            raise ValueError("Unexpected empty API response")
    except Exception as exc:
        print(f"[Extract] Live API unavailable ({exc}); using fallback sample snapshot.")
        records = _fallback_sample_data()
        source = "fallback_sample"

    payload = {
        "ingested_at": ts.isoformat(),
        "source": source,
        "record_count": len(records),
        "records": records,
    }
    raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Bronze] Saved {len(records)} raw records ({source}) -> {raw_path.name}")
    return raw_path, source


def transform_to_silver(raw_path: Path) -> Path:
    """Silver Layer: clean, type-cast, deduplicate, and save normalized CSV."""
    _ensure_dirs()
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    ingested_at = payload["ingested_at"]
    df = pd.DataFrame(payload["records"])

    required_cols = [
        "id",
        "symbol",
        "name",
        "current_price",
        "market_cap",
        "market_cap_rank",
        "total_volume",
        "high_24h",
        "low_24h",
        "price_change_percentage_24h",
        "last_updated",
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = None

    clean = df[required_cols].copy()
    clean["id"] = clean["id"].astype(str).str.strip().str.lower()
    clean["symbol"] = clean["symbol"].astype(str).str.strip().str.upper()
    clean["name"] = clean["name"].astype(str).str.strip()

    numeric_cols = [
        "current_price",
        "market_cap",
        "market_cap_rank",
        "total_volume",
        "high_24h",
        "low_24h",
        "price_change_percentage_24h",
    ]
    for col in numeric_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    clean = clean.dropna(subset=["id", "current_price"])
    clean = clean[clean["current_price"] > 0]
    clean = clean.drop_duplicates(subset=["id"], keep="first")

    # Derive analytical features
    clean["high_24h"] = clean["high_24h"].fillna(clean["current_price"])
    clean["low_24h"] = clean["low_24h"].fillna(clean["current_price"])
    clean["price_change_percentage_24h"] = clean["price_change_percentage_24h"].fillna(0.0)
    clean["intraday_range_pct"] = (
        (clean["high_24h"] - clean["low_24h"]) / clean["current_price"] * 100.0
    ).round(4)
    clean["liquidity_ratio"] = (
        clean["total_volume"] / clean["market_cap"].replace(0, pd.NA)
    ).fillna(0.0).round(6)
    clean["momentum_tier"] = pd.cut(
        clean["price_change_percentage_24h"],
        bins=[-float("inf"), -2.0, 2.0, float("inf")],
        labels=["Bearish", "Neutral", "Bullish"],
    ).astype(str)

    clean["ingested_at"] = ingested_at
    ts_dt = pd.to_datetime(ingested_at, utc=True)
    clean["date_key"] = int(ts_dt.strftime("%Y%m%d%H"))

    silver_path = SILVER_DIR / f"markets_silver_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}.csv"
    clean.to_csv(silver_path, index=False)
    print(f"[Silver] Cleaned {len(clean)} rows -> {silver_path.name}")
    return silver_path


def _init_star_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS dim_asset (
            asset_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            name TEXT NOT NULL,
            first_seen_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS dim_date (
            date_key INTEGER PRIMARY KEY,
            full_date TEXT NOT NULL,
            year INTEGER NOT NULL,
            month INTEGER NOT NULL,
            day INTEGER NOT NULL,
            hour INTEGER NOT NULL,
            day_of_week TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS fact_market_snapshot (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_id TEXT NOT NULL,
            date_key INTEGER NOT NULL,
            current_price_usd REAL NOT NULL,
            market_cap_usd REAL,
            total_volume_usd REAL,
            price_change_pct_24h REAL,
            high_24h_usd REAL,
            low_24h_usd REAL,
            market_cap_rank INTEGER,
            intraday_range_pct REAL,
            liquidity_ratio REAL,
            momentum_tier TEXT,
            ingested_at TEXT NOT NULL,
            FOREIGN KEY (asset_id) REFERENCES dim_asset(asset_id),
            FOREIGN KEY (date_key) REFERENCES dim_date(date_key)
        );
        """
    )


def load_star_schema(silver_path: Path, db_path: Path = DB_PATH) -> int:
    """Gold Layer: upsert dimension tables and append fact snapshots in SQLite."""
    df = pd.read_csv(silver_path)
    ts_dt = pd.to_datetime(df["ingested_at"].iloc[0], utc=True)

    with sqlite3.connect(db_path) as conn:
        _init_star_schema(conn)

        # Upsert dim_asset
        asset_rows = [
            (row.id, row.symbol, row.name, row.ingested_at)
            for row in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO dim_asset (asset_id, symbol, name, first_seen_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(asset_id) DO UPDATE SET
                symbol = excluded.symbol,
                name = excluded.name;
            """,
            asset_rows,
        )

        # Upsert dim_date
        date_key = int(df["date_key"].iloc[0])
        conn.execute(
            """
            INSERT OR IGNORE INTO dim_date (date_key, full_date, year, month, day, hour, day_of_week)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                date_key,
                ts_dt.strftime("%Y-%m-%d"),
                int(ts_dt.year),
                int(ts_dt.month),
                int(ts_dt.day),
                int(ts_dt.hour),
                ts_dt.strftime("%A"),
            ),
        )

        # Append fact_market_snapshot
        fact_rows = [
            (
                row.id,
                int(row.date_key),
                float(row.current_price),
                float(row.market_cap) if pd.notna(row.market_cap) else None,
                float(row.total_volume) if pd.notna(row.total_volume) else None,
                float(row.price_change_percentage_24h),
                float(row.high_24h),
                float(row.low_24h),
                int(row.market_cap_rank) if pd.notna(row.market_cap_rank) else None,
                float(row.intraday_range_pct),
                float(row.liquidity_ratio),
                str(row.momentum_tier),
                str(row.ingested_at),
            )
            for row in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO fact_market_snapshot (
                asset_id, date_key, current_price_usd, market_cap_usd,
                total_volume_usd, price_change_pct_24h, high_24h_usd, low_24h_usd,
                market_cap_rank, intraday_range_pct, liquidity_ratio, momentum_tier, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            fact_rows,
        )
        conn.commit()

    print(f"[Gold] Loaded {len(fact_rows)} fact rows into Star Schema ({db_path.name})")
    return len(fact_rows)


def build_analytical_marts(db_path: Path = DB_PATH) -> Dict[str, Path]:
    """Materialize Gold analytical tables in SQLite and export CSV reports."""
    _ensure_dirs()
    with sqlite3.connect(db_path) as conn:
        # 1. Latest market overview KPIs
        overview_sql = """
            WITH latest AS (
                SELECT * FROM fact_market_snapshot
                WHERE date_key = (SELECT MAX(date_key) FROM fact_market_snapshot)
            )
            SELECT
                MAX(date_key) AS date_key,
                COUNT(*) AS assets_tracked,
                ROUND(SUM(market_cap_usd), 2) AS total_market_cap_usd,
                ROUND(SUM(total_volume_usd), 2) AS total_volume_24h_usd,
                ROUND(AVG(price_change_pct_24h), 4) AS avg_price_change_pct_24h,
                ROUND(MAX(price_change_pct_24h), 4) AS top_gainer_pct_24h,
                ROUND(MIN(price_change_pct_24h), 4) AS top_loser_pct_24h
            FROM latest
        """
        df_overview = pd.read_sql_query(overview_sql, conn)
        df_overview.to_sql("mart_market_overview", conn, if_exists="replace", index=False)

        # 2. Asset performance & liquidity table
        asset_sql = """
            WITH latest AS (
                SELECT * FROM fact_market_snapshot
                WHERE date_key = (SELECT MAX(date_key) FROM fact_market_snapshot)
            )
            SELECT
                a.symbol,
                a.name,
                f.market_cap_rank,
                ROUND(f.current_price_usd, 4) AS current_price_usd,
                ROUND(f.market_cap_usd, 2) AS market_cap_usd,
                ROUND(f.total_volume_usd, 2) AS total_volume_usd,
                ROUND(f.price_change_pct_24h, 4) AS price_change_pct_24h,
                ROUND(f.intraday_range_pct, 4) AS intraday_range_pct,
                ROUND(f.liquidity_ratio, 6) AS liquidity_ratio,
                f.momentum_tier,
                d.full_date
            FROM latest f
            JOIN dim_asset a ON f.asset_id = a.asset_id
            JOIN dim_date d ON f.date_key = d.date_key
            ORDER BY f.market_cap_rank ASC
        """
        df_assets = pd.read_sql_query(asset_sql, conn)
        df_assets.to_sql("mart_asset_performance", conn, if_exists="replace", index=False)

        # 3. Daily aggregated summary
        daily_sql = """
            SELECT
                d.full_date,
                COUNT(DISTINCT f.asset_id) AS distinct_assets,
                COUNT(*) AS snapshot_rows,
                ROUND(AVG(f.price_change_pct_24h), 4) AS avg_change_pct_24h,
                ROUND(AVG(f.intraday_range_pct), 4) AS avg_intraday_range_pct
            FROM fact_market_snapshot f
            JOIN dim_date d ON f.date_key = d.date_key
            GROUP BY d.full_date
            ORDER BY d.full_date DESC
        """
        df_daily = pd.read_sql_query(daily_sql, conn)
        df_daily.to_sql("mart_daily_summary", conn, if_exists="replace", index=False)

    paths = {
        "market_overview": ANALYTICS_DIR / "mart_market_overview.csv",
        "asset_performance": ANALYTICS_DIR / "mart_asset_performance.csv",
        "daily_summary": ANALYTICS_DIR / "mart_daily_summary.csv",
    }
    df_overview.to_csv(paths["market_overview"], index=False)
    df_assets.to_csv(paths["asset_performance"], index=False)
    df_daily.to_csv(paths["daily_summary"], index=False)

    print(f"[Marts] Exported analytical CSVs to {ANALYTICS_DIR}")
    return paths


def run_data_quality_checks(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Validate row counts, null constraints, and referential integrity."""
    with sqlite3.connect(db_path) as conn:
        dim_asset_cnt = conn.execute("SELECT COUNT(*) FROM dim_asset").fetchone()[0]
        dim_date_cnt = conn.execute("SELECT COUNT(*) FROM dim_date").fetchone()[0]
        fact_cnt = conn.execute("SELECT COUNT(*) FROM fact_market_snapshot").fetchone()[0]
        null_prices = conn.execute(
            "SELECT COUNT(*) FROM fact_market_snapshot WHERE current_price_usd IS NULL OR current_price_usd <= 0"
        ).fetchone()[0]
        orphan_facts = conn.execute(
            """
            SELECT COUNT(*) FROM fact_market_snapshot f
            LEFT JOIN dim_asset a ON f.asset_id = a.asset_id
            WHERE a.asset_id IS NULL
            """
        ).fetchone()[0]

    checks = {
        "dim_asset_rows": dim_asset_cnt,
        "dim_date_rows": dim_date_cnt,
        "fact_snapshot_rows": fact_cnt,
        "invalid_prices": null_prices,
        "orphan_fact_rows": orphan_facts,
        "passed": dim_asset_cnt > 0 and dim_date_cnt > 0 and fact_cnt > 0 and null_prices == 0 and orphan_facts == 0,
    }
    print(f"[DQ] {json.dumps(checks)}")
    if not checks["passed"]:
        raise AssertionError(f"Data quality checks failed: {checks}")
    return checks


def run_pipeline() -> Dict[str, Any]:
    """Execute the full Bronze → Silver → Gold → Marts → DQ pipeline."""
    raw_path, source = extract_live_api()
    silver_path = transform_to_silver(raw_path)
    loaded = load_star_schema(silver_path)
    marts = build_analytical_marts()
    dq = run_data_quality_checks()
    return {
        "source": source,
        "raw_path": str(raw_path),
        "silver_path": str(silver_path),
        "rows_loaded": loaded,
        "marts": {k: str(v) for k, v in marts.items()},
        "data_quality": dq,
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("\nPipeline completed successfully.")
