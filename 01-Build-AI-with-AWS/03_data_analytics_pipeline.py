"""
Lab 3 Reference Script: AWS Data Analytics Processing Challenge
===============================================================
Demonstrates a serverless AWS data analytics workflow using boto3:
1. Uploading raw CSV/JSON datasets to an Amazon S3 data lake (raw/ prefix).
2. Triggering an AWS Glue Crawler to catalog schema metadata.
3. Running an Amazon Athena SQL query over the cataloged table and fetching results.

Prerequisites:
    pip install boto3
    AWS credentials with S3, Glue, and Athena permissions.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import boto3
from botocore.exceptions import BotoCoreError, ClientError


def upload_to_s3(
    local_path: str | Path, bucket: str, s3_key: str, region: str = "us-east-1"
) -> str:
    """Upload a local raw dataset to Amazon S3."""
    s3 = boto3.client("s3", region_name=region)
    s3.upload_file(str(local_path), bucket, s3_key)
    return f"s3://{bucket}/{s3_key}"


def start_glue_crawler(crawler_name: str, region: str = "us-east-1") -> str:
    """Start an AWS Glue crawler to refresh Data Catalog table definitions."""
    glue = boto3.client("glue", region_name=region)
    glue.start_crawler(Name=crawler_name)
    state = glue.get_crawler(Name=crawler_name)["Crawler"]["State"]
    return state


def run_athena_query(
    query: str,
    database: str,
    output_s3_uri: str,
    region: str = "us-east-1",
    poll_seconds: float = 2.0,
    timeout_seconds: float = 120.0,
) -> List[Dict[str, Any]]:
    """Execute an SQL query in Amazon Athena and return parsed rows."""
    athena = boto3.client("athena", region_name=region)
    start_resp = athena.start_query_execution(
        QueryString=query,
        QueryExecutionContext={"Database": database},
        ResultConfiguration={"OutputLocation": output_s3_uri},
    )
    execution_id = start_resp["QueryExecutionId"]

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        status_resp = athena.get_query_execution(QueryExecutionId=execution_id)
        state = status_resp["QueryExecution"]["Status"]["State"]
        if state == "SUCCEEDED":
            break
        if state in {"FAILED", "CANCELLED"}:
            reason = status_resp["QueryExecution"]["Status"].get("StateChangeReason", state)
            raise RuntimeError(f"Athena query {state}: {reason}")
        time.sleep(poll_seconds)
    else:
        raise TimeoutError(f"Athena query {execution_id} timed out.")

    results = athena.get_query_results(QueryExecutionId=execution_id)
    rows = results.get("ResultSet", {}).get("Rows", [])
    if not rows:
        return []

    headers = [col.get("VarCharValue", "") for col in rows[0]["Data"]]
    parsed: List[Dict[str, Any]] = []
    for row in rows[1:]:
        values = [col.get("VarCharValue", "") for col in row["Data"]]
        parsed.append(dict(zip(headers, values)))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="AWS Data Analytics Pipeline Helper")
    parser.add_argument("--database", default="analytics_db")
    parser.add_argument("--output-s3", default="s3://my-analytics-bucket/athena-results/")
    parser.add_argument("--crawler", help="Optional AWS Glue crawler name to start.")
    parser.add_argument("--upload-file", help="Optional local file to upload to S3.")
    parser.add_argument("--bucket", help="S3 bucket for --upload-file.")
    parser.add_argument("--s3-key", default="raw/events.csv")
    parser.add_argument(
        "--query",
        default="SELECT event_type, COUNT(*) AS event_count FROM events GROUP BY event_type LIMIT 10;",
    )
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--dry-run", action="store_true", help="Print sample output.")
    args = parser.parse_args()

    if args.dry_run:
        sample = {
            "pipeline_steps": ["S3 raw upload", "Glue Crawler catalog", "Athena SQL query"],
            "query": args.query,
            "sample_rows": [
                {"event_type": "page_view", "event_count": "1420"},
                {"event_type": "purchase", "event_count": "86"},
            ],
        }
        print(json.dumps(sample, indent=2))
        return

    try:
        if args.upload_file and args.bucket:
            uri = upload_to_s3(args.upload_file, args.bucket, args.s3_key, args.region)
            print(f"Uploaded raw dataset to {uri}")

        if args.crawler:
            state = start_glue_crawler(args.crawler, args.region)
            print(f"Glue crawler '{args.crawler}' state: {state}")

        rows = run_athena_query(args.query, args.database, args.output_s3, args.region)
        print(json.dumps(rows, indent=2))
    except (BotoCoreError, ClientError, RuntimeError, TimeoutError) as exc:
        print(f"[AWS Error] {exc}")


if __name__ == "__main__":
    main()
