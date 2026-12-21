# System Architecture

## Problem Statement

Students frequently track expenses informally or not at all, making it hard to see where money actually goes each month. **Personal Finance Intelligence** accepts uploaded monthly expense records, cleans and persists them in a structured SQL database, extracts behavioral insights with EDA and ML, and serves predictions, anomaly alerts, and spending charts through a web dashboard.

## High-Level Data Flow

```mermaid
flowchart LR
    A["CSV / Excel Upload"] --> B["Data Cleaning & Preprocessing (Pandas / NumPy)"]
    B --> C[("SQL Database (SQLAlchemy)")]
    C --> D["EDA & Expense Analysis (Matplotlib / Seaborn)"]
    C --> E["ML Pipeline (Scikit-learn)"]
    E --> E1["Expense Classification"]
    E --> E2["Spending Prediction"]
    E --> E3["Anomaly Detection"]
    E --> E4["K-Means Segmentation"]
    D --> F["Web API & Dashboard (FastAPI / Jinja2)"]
    E1 --> F
    E2 --> F
    E3 --> F
    E4 --> F
```

## Component Breakdown

| Layer | Responsibility | Key Libraries |
| --- | --- | --- |
| **Ingestion** | Accept user-uploaded `.csv` / `.xlsx` files or synthetic student datasets | Pandas, OpenPyXL, `python-multipart` |
| **Preprocessing** | Parse dates, sanitize `₹` amounts, standardize casing, deduplicate rows, engineer time features | Pandas, NumPy |
| **Storage** | Persist cleaned transactions and model outputs; support analytical SQL aggregations | SQLAlchemy (SQLite / PostgreSQL via `psycopg2-binary`) |
| **EDA & Reporting** | Compute monthly/category totals and visualize spending distributions and outliers | Matplotlib, Seaborn |
| **ML Pipeline** | Train, evaluate, and save models for classification, forecasting, anomalies, and clustering | Scikit-learn, SciPy, Joblib |
| **Web / Dashboard** | Serve upload forms, JSON API endpoints, and rendered charts/insights | FastAPI, Uvicorn, Jinja2, Pydantic *(or Flask)* |

> **Stack Note:** `requirements.txt` currently includes **FastAPI + Uvicorn + Jinja2** for the web layer and **SQLAlchemy + psycopg2-binary** for database access. Local development can use SQLite via SQLAlchemy without running a separate database server.

## Folder Responsibilities

```text
FinancialIntelligence/
├── Datasets/
│   ├── raw/         # Unmodified input files (source of truth)
│   ├── processed/   # Cleaned, validated, feature-engineered tables
│   └── synthetic/   # Reproducible generated datasets for dev & testing
├── Models/          # Serialized trained estimators (.pkl, excluded via .gitignore)
├── Notebooks/       # Exploratory analysis, model comparisons, and prototypes
├── Src/             # Modular production Python scripts and web app entrypoint
├── docs/            # Architecture, dataset, ML, and setup documentation
├── .gitignore       # Excludes .venv, checkpoints, local DBs, .pkl, and .env
├── LICENSE          # MIT License
├── README.md        # Repository overview and doc index
└── requirements.txt # Pinned environment dependencies
```

## Design Principles

- **Keep raw data immutable:** never overwrite files in `Datasets/raw/`.
- **Baselines first:** validate simple statistical/SQL calculations (monthly sums, IQR outliers, Linear Regression) before comparing more complex models.
- **Reproducibility:** keep notebooks in `Notebooks/`, move reusable logic into `Src/`, and track dependencies in `requirements.txt`.
- **Clean repository hygiene:** ignore virtual environments, Jupyter checkpoints, local SQLite `.db` files, secrets (`.env`), and binary model artifacts (`Models/*.pkl`).
