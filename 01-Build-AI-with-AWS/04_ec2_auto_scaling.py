"""
Lab 4 Reference Script: Amazon EC2 Auto Scaling Challenge
========================================================
Demonstrates inspecting and managing EC2 Auto Scaling Groups (ASGs) and
target-tracking scaling policies using boto3 for high availability:
1. Listing Auto Scaling Groups and summarizing desired/min/max capacity.
2. Creating or updating a CPU Target Tracking Scaling Policy.
3. Inspecting recent scaling activities.

Prerequisites:
    pip install boto3
    AWS credentials with autoscaling:Describe* and autoscaling:PutScalingPolicy permissions.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import boto3
from botocore.exceptions import BotoCoreError, ClientError


def describe_asgs(region: str = "us-east-1") -> List[Dict[str, Any]]:
    """Return a concise summary of all EC2 Auto Scaling Groups in a region."""
    asg = boto3.client("autoscaling", region_name=region)
    response = asg.describe_auto_scaling_groups()
    summaries = []
    for group in response.get("AutoScalingGroups", []):
        instances = group.get("Instances", [])
        healthy = sum(1 for i in instances if i.get("HealthStatus") == "Healthy")
        summaries.append(
            {
                "name": group.get("AutoScalingGroupName"),
                "min_size": group.get("MinSize"),
                "desired_capacity": group.get("DesiredCapacity"),
                "max_size": group.get("MaxSize"),
                "instance_count": len(instances),
                "healthy_instances": healthy,
                "availability_zones": group.get("AvailabilityZones", []),
            }
        )
    return summaries


def put_cpu_target_tracking_policy(
    asg_name: str,
    policy_name: str = "cpu-target-tracking-50",
    target_cpu: float = 50.0,
    region: str = "us-east-1",
) -> Dict[str, Any]:
    """Attach or update a target-tracking scaling policy based on average CPU."""
    asg = boto3.client("autoscaling", region_name=region)
    response = asg.put_scaling_policy(
        AutoScalingGroupName=asg_name,
        PolicyName=policy_name,
        PolicyType="TargetTrackingScaling",
        TargetTrackingConfiguration={
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "ASGAverageCPUUtilization"
            },
            "TargetValue": target_cpu,
        },
    )
    return {
        "asg_name": asg_name,
        "policy_name": policy_name,
        "target_cpu": target_cpu,
        "policy_arn": response.get("PolicyARN", ""),
    }


def list_recent_activities(
    asg_name: str, max_records: int = 5, region: str = "us-east-1"
) -> List[Dict[str, Any]]:
    """Fetch recent scaling activity logs for an Auto Scaling Group."""
    asg = boto3.client("autoscaling", region_name=region)
    response = asg.describe_scaling_activities(
        AutoScalingGroupName=asg_name, MaxRecords=max_records
    )
    return [
        {
            "description": a.get("Description"),
            "status_code": a.get("StatusCode"),
            "start_time": str(a.get("StartTime")),
            "cause": a.get("Cause"),
        }
        for a in response.get("Activities", [])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Amazon EC2 Auto Scaling Helper")
    parser.add_argument("--asg-name", help="Target Auto Scaling Group name.")
    parser.add_argument("--target-cpu", type=float, default=50.0)
    parser.add_argument(
        "--apply-policy",
        action="store_true",
        help="Attach a CPU target-tracking policy to --asg-name.",
    )
    parser.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    parser.add_argument("--dry-run", action="store_true", help="Print sample output.")
    args = parser.parse_args()

    if args.dry_run:
        sample = {
            "auto_scaling_groups": [
                {
                    "name": "web-app-asg",
                    "min_size": 2,
                    "desired_capacity": 2,
                    "max_size": 6,
                    "instance_count": 2,
                    "healthy_instances": 2,
                    "availability_zones": ["us-east-1a", "us-east-1b"],
                }
            ],
            "policy_preview": {
                "PolicyType": "TargetTrackingScaling",
                "Metric": "ASGAverageCPUUtilization",
                "TargetValue": args.target_cpu,
            },
        }
        print(json.dumps(sample, indent=2))
        return

    try:
        if args.asg_name and args.apply_policy:
            result = put_cpu_target_tracking_policy(
                args.asg_name, target_cpu=args.target_cpu, region=args.region
            )
            print(json.dumps(result, indent=2))
        elif args.asg_name:
            print(json.dumps(list_recent_activities(args.asg_name, region=args.region), indent=2))
        else:
            print(json.dumps(describe_asgs(args.region), indent=2))
    except (BotoCoreError, ClientError) as exc:
        print(f"[AWS Error] {exc}")


if __name__ == "__main__":
    main()
