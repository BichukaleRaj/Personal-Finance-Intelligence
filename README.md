# Personal-Finance-Intelligence

An AI/ML-powered personal finance application that analyzes student transactions, identifies spending patterns, predicts future expenses, detects unusual transactions, and generates intelligent financial insights.

## Overview

A student uploads their monthly expense records (CSV or Excel). The system cleans and stores the transactions, breaks down where money goes, automatically classifies uncategorized entries, flags unusually high spending, clusters spending habits, and forecasts next month's total expenses.

### Example Input

| Date | Description | Category | Amount (₹) |
| --- | --- | --- | --- |
| 01 Dec | Canteen lunch | Food | 150 |
| 02 Dec | Bus pass recharge | Travel | 80 |
| 03 Dec | Jacket online | Shopping | 900 |
| 04 Dec | Dinner mess | Food | 200 |

## Planned Features

1. **Expense Analysis** — Monthly spending totals, trends, and category-wise breakdowns.
2. **Expense Classification** — Automatically categorize transactions from descriptions.
3. **Spending Prediction** — Predict next month's expenses (Linear Regression vs. Random Forest).
4. **Anomaly Detection** — Identify unusually high or unexpected transactions.
5. **Spending Segmentation** — Group spending patterns using K-Means clustering.
6. **Web Dashboard** — Upload records and inspect spending insights and charts.

## Tech Stack

Based on the current `requirements.txt`:

- **Data & Analysis:** Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn, OpenPyXL
- **Machine Learning:** Scikit-learn, Joblib
- **Database:** SQLAlchemy (SQLite for local development; `psycopg2-binary` installed for PostgreSQL option)
- **Web / API Layer:** FastAPI, Uvicorn, Jinja2, Pydantic, `python-multipart` *(note: Flask is an alternative option if preferred)*
- **Notebooks & Tooling:** JupyterLab / Notebook, Git & GitHub

## Project Structure

```text
FinancialIntelligence/
├── Datasets/
│   ├── raw/         # Original uploaded expense CSV/XLSX files
│   ├── processed/   # Cleaned and feature-engineered datasets
│   └── synthetic/   # Generated sample student expense datasets
├── Models/          # Saved ML models (.pkl, ignored by Git)
├── Notebooks/       # Jupyter notebooks for EDA and experimentation
├── Src/             # Python scripts (cleaning, DB, ML pipeline, web app)
├── docs/            # Project documentation
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Documentation

- [System Architecture](docs/architecture.md) — Problem statement, data flow diagram, and layer breakdown
- [Dataset & Schema](docs/dataset.md) — Input schema, sample rows, derived features, and cleaning rules
- [ML Models & Approach](docs/models.md) — Algorithms, evaluation metrics, and modeling strategy
- [Setup & Usage Guide](docs/setup.md) — Environment setup, installation, and Git workflow

## Status

Currently in **project setup and documentation phase**. Data generation, EDA notebooks, SQL database layer, ML modules, and dashboard endpoints are next.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
