# Breast Cancer MLOps Platform

An end-to-end MLOps learning project built using Databricks,
PySpark, MLflow, Unity Catalog, GitHub Actions and Python.

## Architecture

Data Ingestion
    ↓
Delta Lake (Bronze → Silver → Gold)
    ↓
Data Validation and Feature Engineering
    ↓
MLflow Experiment Tracking
    ↓
Model Evaluation and Quality Gates
    ↓
Unity Catalog Model Registry
    ↓
Champion Model Alias
    ↓
Databricks Model Serving
    ↓
Data Drift Monitoring (PSI)
    ↓
Retraining and Model Promotion

## Technology Stack

- Databricks and PySpark
- Delta Lake and Unity Catalog
- Python and scikit-learn
- MLflow experiment tracking
- Model Registry and champion aliases
- Databricks Jobs and Model Serving
- Population Stability Index (PSI)
- Git and GitHub
- GitHub Actions CI/CD
- pytest and Ruff

## Project Structure

    breast-cancer-mlops/
    ├── .github/
    │   └── workflows/
    │       ├── ci.yml
    │       └── deploy.yml
    ├── resources/
    │   └── breast_cancer_job.yml
    ├── src/
    │   ├── hello.py
    │   └── mlops_utils.py
    ├── tests/
    │   └── test_mlops_utils.py
    ├── databricks.yml
    ├── requirements.txt
    └── README.md

## Automated Testing

Run locally:

    python -m pip install -r requirements.txt
    python -m pytest -v
    ruff check src/ tests/
    ruff format --check src/ tests/

## CI/CD

GitHub Actions performs:
- Python dependency installation
- Ruff linting and formatting checks
- pytest unit tests
- Databricks Asset Bundle validation

A separate manually triggered workflow deploys the
Asset Bundle and executes the Databricks test job.

## Model Monitoring

PSI is used to identify feature distribution changes.

- PSI < 0.10: Low drift
- PSI 0.10–0.25: Moderate drift
- PSI >= 0.25: High drift

These are educational monitoring thresholds, not
clinical or universal production standards.

## Disclaimer

This project uses the scikit-learn Breast Cancer
Wisconsin dataset for educational purposes only.
It is not intended for medical diagnosis or clinical use.
