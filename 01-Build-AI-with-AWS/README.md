# 01 — Build AI with AWS

Hands-on cloud AI, Generative AI, data analytics, and high-availability labs completed on the **QA Platform** (`platform.qa.com`) as part of the Saras AI Institute PBL curriculum.

**Learner:** Pranay Oberoi (`pranay.oberoi01@sarasai.org`)  
**Instructor:** Andrew Burchill  
**Status:** All 4 labs **Passed**

---

## Completion Proof

![AWS QA Labs Completion Screenshot](Screenshot%202026-12-24%20205003.png)

---

## Completed Labs Summary

| # | Lab Title | Type | Level | Duration | Status | Reference Script |
|---|---|---|---|---|---|---|
| 1 | Automate Image Labeling with Amazon Rekognition | Hands-on Lab | Beginner | Up to 1h | Passed | [`01_rekognition_image_labeling.py`](01_rekognition_image_labeling.py) |
| 2 | Employing Generative AI for Development With Amazon Bedrock | Hands-on Lab | Beginner | Up to 1h 30m | Passed | [`02_bedrock_genai_dev.py`](02_bedrock_genai_dev.py) |
| 3 | AWS Data Analytics Processing Challenge | Lab Challenge | Beginner | Up to 1h 15m | Passed | [`03_data_analytics_pipeline.py`](03_data_analytics_pipeline.py) |
| 4 | Amazon Elastic Compute Cloud (EC2) Auto Scaling Challenge | Lab Challenge | Beginner | Up to 1h 30m | Passed | [`04_ec2_auto_scaling.py`](04_ec2_auto_scaling.py) |

---

## Reference Scripts

Each script uses `boto3`, includes proper type hints and error handling, and supports a `--dry-run` flag so you can preview output locally without AWS credentials.

### 1. Amazon Rekognition Image Labeling
- Detects object, scene, and concept labels from either an **S3 object** or a **local image file**.
- Filters labels by confidence threshold (`--min-confidence`) and optionally writes normalized JSON metadata back to S3.
```bash
python 01_rekognition_image_labeling.py --dry-run
python 01_rekognition_image_labeling.py --s3-bucket my-bucket --s3-key images/sample.jpg --output-key labels/sample.json
```

### 2. Amazon Bedrock Generative AI Development
- Uses the unified **Bedrock Converse API** (`bedrock-runtime`) to generate text or production-ready code with token usage tracking.
- Lists available text-output foundation models in the active AWS region.
```bash
python 02_bedrock_genai_dev.py --dry-run
python 02_bedrock_genai_dev.py --mode code --prompt "Write a Lambda handler that validates S3 uploads"
python 02_bedrock_genai_dev.py --mode list-models --region us-east-1
```

### 3. AWS Data Analytics Processing Challenge
- Demonstrates an end-to-end serverless analytics pattern:
  1. Upload raw CSV/JSON data to **Amazon S3**.
  2. Trigger an **AWS Glue Crawler** to catalog schemas.
  3. Execute SQL queries via **Amazon Athena** and parse results.
```bash
python 03_data_analytics_pipeline.py --dry-run
python 03_data_analytics_pipeline.py --database analytics_db --output-s3 s3://my-bucket/athena-results/
```

### 4. Amazon EC2 Auto Scaling Challenge
- Lists **Auto Scaling Groups** with capacity and instance health summaries across Availability Zones.
- Attaches/updates a **Target Tracking Scaling Policy** (`ASGAverageCPUUtilization`) and inspects recent scaling activities.
```bash
python 04_ec2_auto_scaling.py --dry-run
python 04_ec2_auto_scaling.py --asg-name web-app-asg --target-cpu 50 --apply-policy
```

---

## Prerequisites

```bash
pip install boto3
aws configure
```

> **Security Note:** Never hard-code AWS access keys or secret keys in scripts. Use environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`), AWS CLI profiles, or IAM roles.
