# Flipkart Customer Support Satisfaction Analysis

An educational customer-support analytics project using the supplied 85,907-row support dataset. It studies CSAT patterns and evaluates a classifier for low CSAT (score 1–3) using a chronological train/validation/test split.

**Initial finding:** the selected model ranks low-satisfaction cases only modestly better than a no-information baseline, and an alert threshold that catches nearly all low ratings would flag almost nine in ten tickets. It is not ready for automatic decisions.

## Run

Install dependencies with `pip install -r requirements.txt`, then run `python run_project.py` from this folder. The notebook `Flipkart_Customer_Support.ipynb` runs the same analysis.

## Contents

- `run_project.py`: data preparation, 22 charts, planned association tests, validation, holdout evaluation, and model artifact creation.
- `Flipkart_Customer_Support.ipynb`: notebook front end for the full run.
- `Project_Report.md`: findings, evaluation, limitations, and recommendations.
- `Video_Presentation_Script.md`: timed narration outline for the brief’s seven-minute presentation.
- `outputs/`: metrics, statistical test results, figures, and a candidate model.
- `source_materials/`: supplied templates and presentation brief.

The CSV includes ticket/order IDs and staff names. `.gitignore` excludes it from Git by default. Do not publish the raw source data without permission to share it. The saved model is an experiment and is not approved for live customer or employee decisions.
