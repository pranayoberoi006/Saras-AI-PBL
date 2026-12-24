"""
Lab 1 Reference Script: Automate Image Labeling with Amazon Rekognition
=====================================================================
Demonstrates automated image labeling using Amazon Rekognition via boto3:
1. Detecting labels from an image stored in Amazon S3 (or local bytes).
2. Filtering labels by confidence threshold and category.
3. Saving structured label metadata as JSON (ready to upload back to S3
   or trigger downstream workflows via AWS Lambda / EventBridge).

Prerequisites:
    pip install boto3
    AWS credentials configured (env vars, ~/.aws/credentials, or IAM role)
    with rekognition:DetectLabels and s3:GetObject / s3:PutObject permissions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import boto3
from botocore.exceptions import BotoCoreError, ClientError


def detect_labels_from_s3(
    bucket: str,
    key: str,
    region: str = "us-east-1",
    max_labels: int = 15,
    min_confidence: float = 75.0,
) -> List[Dict[str, Any]]:
    """Detect object, scene, and concept labels for an image stored in S3."""
    client = boto3.client("rekognition", region_name=region)
    response = client.detect_labels(
        Image={"S3Object": {"Bucket": bucket, "Name": key}},
        MaxLabels=max_labels,
        MinConfidence=min_confidence,
    )
    return _format_labels(response.get("Labels", []))


def detect_labels_from_file(
    image_path: str | Path,
    region: str = "us-east-1",
    max_labels: int = 15,
    min_confidence: float = 75.0,
) -> List[Dict[str, Any]]:
    """Detect labels for a local image file passed as raw bytes."""
    image_bytes = Path(image_path).read_bytes()
    client = boto3.client("rekognition", region_name=region)
    response = client.detect_labels(
        Image={"Bytes": image_bytes},
        MaxLabels=max_labels,
        MinConfidence=min_confidence,
    )
    return _format_labels(response.get("Labels", []))


def _format_labels(raw_labels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize Rekognition response labels into clean, serializable dicts."""
    formatted = []
    for label in raw_labels:
        formatted.append(
            {
                "name": label.get("Name"),
                "confidence": round(float(label.get("Confidence", 0.0)), 2),
                "categories": [c.get("Name") for c in label.get("Categories", [])],
                "parents": [p.get("Name") for p in label.get("Parents", [])],
                "instance_count": len(label.get("Instances", [])),
            }
        )
    return formatted


def save_labels_to_s3(
    bucket: str, output_key: str, payload: Dict[str, Any], region: str = "us-east-1"
) -> None:
    """Persist labeling results as a JSON object in Amazon S3."""
    s3 = boto3.client("s3", region_name=region)
    s3.put_object(
        Bucket=bucket,
        Key=output_key,
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Amazon Rekognition Image Labeling")
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--image", help="Path to a local image file (JPG/PNG).")
    source.add_argument("--s3-bucket", help="S3 bucket containing the image.")
    parser.add_argument("--s3-key", help="S3 object key (required with --s3-bucket).")
    parser.add_argument("--output-key", help="Optional S3 key to write JSON results.")
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--min-confidence", type=float, default=75.0)
    parser.add_argument("--max-labels", type=int, default=15)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print example output without calling AWS.",
    )
    args = parser.parse_args()

    if args.dry_run or (not args.image and not args.s3_bucket):
        sample = {
            "source": "dry-run-example",
            "labels": [
                {"name": "Mountain", "confidence": 98.42, "categories": ["Nature and Outdoors"], "parents": ["Outdoors"], "instance_count": 0},
                {"name": "Sky", "confidence": 96.15, "categories": ["Nature and Outdoors"], "parents": [], "instance_count": 0},
                {"name": "Tree", "confidence": 91.08, "categories": ["Plants and Flowers"], "parents": ["Plant"], "instance_count": 0},
            ],
        }
        print(json.dumps(sample, indent=2))
        return

    try:
        if args.s3_bucket:
            if not args.s3_key:
                parser.error("--s3-key is required when --s3-bucket is provided.")
            labels = detect_labels_from_s3(
                args.s3_bucket, args.s3_key, args.region, args.max_labels, args.min_confidence
            )
            source_ref = f"s3://{args.s3_bucket}/{args.s3_key}"
        else:
            labels = detect_labels_from_file(
                args.image, args.region, args.max_labels, args.min_confidence
            )
            source_ref = str(Path(args.image).resolve())

        payload = {"source": source_ref, "label_count": len(labels), "labels": labels}
        print(json.dumps(payload, indent=2))

        if args.s3_bucket and args.output_key:
            save_labels_to_s3(args.s3_bucket, args.output_key, payload, args.region)
            print(f"Saved results to s3://{args.s3_bucket}/{args.output_key}")

    except (BotoCoreError, ClientError) as exc:
        print(f"[AWS Error] {exc}")


if __name__ == "__main__":
    main()
