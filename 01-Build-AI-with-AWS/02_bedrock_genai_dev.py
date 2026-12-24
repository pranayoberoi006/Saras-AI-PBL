"""
Lab 2 Reference Script: Employing Generative AI for Development with Amazon Bedrock
====================================================================================
Demonstrates invoking foundation models via Amazon Bedrock Runtime (boto3)
using the unified Converse API for:
1. Text summarization & documentation generation.
2. Code generation & refactoring assistance.
3. Listing available foundation models in a region.

Prerequisites:
    pip install boto3
    AWS credentials with bedrock:InvokeModel and bedrock:ListFoundationModels
    permissions, plus model access enabled in the Bedrock console.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import boto3
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0"
)


def list_text_models(region: str = "us-east-1") -> List[Dict[str, str]]:
    """List foundation models in the region that support text output."""
    bedrock = boto3.client("bedrock", region_name=region)
    response = bedrock.list_foundation_models(byOutputModality="TEXT")
    return [
        {
            "model_id": m.get("modelId", ""),
            "provider": m.get("providerName", ""),
            "name": m.get("modelName", ""),
        }
        for m in response.get("modelSummaries", [])
    ]


def invoke_converse(
    prompt: str,
    system_prompt: str = "You are a helpful cloud engineering assistant.",
    model_id: str = DEFAULT_MODEL_ID,
    region: str = "us-east-1",
    max_tokens: int = 512,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    """Send a prompt to an Amazon Bedrock foundation model via the Converse API."""
    runtime = boto3.client("bedrock-runtime", region_name=region)
    response = runtime.converse(
        modelId=model_id,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={
            "maxTokens": max_tokens,
            "temperature": temperature,
        },
    )

    content_blocks = response.get("output", {}).get("message", {}).get("content", [])
    text = "\n".join(b["text"] for b in content_blocks if "text" in b)
    usage = response.get("usage", {})
    return {
        "model_id": model_id,
        "text": text,
        "usage": {
            "input_tokens": usage.get("inputTokens", 0),
            "output_tokens": usage.get("outputTokens", 0),
            "total_tokens": usage.get("totalTokens", 0),
        },
    }


def generate_code(
    task: str,
    language: str = "Python",
    model_id: str = DEFAULT_MODEL_ID,
    region: str = "us-east-1",
) -> Dict[str, Any]:
    """Generate clean, idiomatic code for a specified development task."""
    system_prompt = (
        f"You are a senior {language} engineer. Return concise, well-documented, "
        "production-ready code with type hints and error handling."
    )
    prompt = f"Write {language} code to accomplish the following task:\n{task}"
    return invoke_converse(
        prompt=prompt,
        system_prompt=system_prompt,
        model_id=model_id,
        region=region,
        max_tokens=800,
        temperature=0.1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Amazon Bedrock GenAI Helper")
    parser.add_argument(
        "--mode",
        choices=["text", "code", "list-models"],
        default="code",
        help="Operation mode.",
    )
    parser.add_argument(
        "--prompt",
        default="Read a JSON file from Amazon S3 and return the parsed dictionary.",
        help="Prompt for text or code generation.",
    )
    parser.add_argument("--language", default="Python")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--dry-run", action="store_true", help="Print sample output.")
    args = parser.parse_args()

    if args.dry_run:
        sample = {
            "mode": args.mode,
            "model_id": args.model_id,
            "text": (
                "def read_s3_json(bucket: str, key: str) -> dict:\n"
                "    import json, boto3\n"
                "    obj = boto3.client('s3').get_object(Bucket=bucket, Key=key)\n"
                "    return json.loads(obj['Body'].read().decode('utf-8'))\n"
            ),
            "usage": {"input_tokens": 42, "output_tokens": 58, "total_tokens": 100},
        }
        print(json.dumps(sample, indent=2))
        return

    try:
        if args.mode == "list-models":
            print(json.dumps(list_text_models(args.region), indent=2))
        elif args.mode == "text":
            print(json.dumps(invoke_converse(args.prompt, model_id=args.model_id, region=args.region), indent=2))
        else:
            print(json.dumps(generate_code(args.prompt, args.language, args.model_id, args.region), indent=2))
    except (BotoCoreError, ClientError) as exc:
        print(f"[AWS Error] {exc}")


if __name__ == "__main__":
    main()
