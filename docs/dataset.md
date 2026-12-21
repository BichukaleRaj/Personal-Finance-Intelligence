# Dataset & Schema

## Sample Input

| Date | Description | Category | Amount (₹) |
| --- | --- | --- | --- |
| 01 Dec | Canteen lunch | Food | 150 |
| 02 Dec | Bus pass recharge | Travel | 80 |
| 03 Dec | Jacket online | Shopping | 900 |
| 04 Dec | Dinner mess | Food | 200 |

> **Note:** `Description` is optional in minimal uploads (`Date`, `Category`, `Amount`) but strongly recommended because automatic expense classification uses the description text.

## Core Column Definitions

| Column | Type | Required | Description |
| --- | --- | --- | --- |
| `Date` | Date (`YYYY-MM-DD`) | Yes | Transaction date; supports common input formats such as `01 Dec`, `01-12-2026`, or `2026-12-01` |
| `Description` | Text | Recommended | Short merchant/item note (e.g., `"Canteen lunch"`, `"Metro card"`) used by the classifier |
| `Category` | Text | Optional* | Expense category; if missing, predicted by the classification model or labeled `Uncategorized` |
| `Amount` | Float (`>= 0`) | Yes | Transaction value in Indian Rupees (`₹`) |

## Standard Categories (Planned)

- `Food` — Canteen, mess, restaurants, snacks, groceries
- `Travel` — Bus, metro, auto, fuel, train tickets
- `Shopping` — Clothes, gadgets, online orders, accessories
- `Bills` — Rent, electricity, mobile recharge, internet, subscriptions
- `Education` — Books, stationery, courses, exam fees
- `Entertainment` — Movies, outings, gaming, streaming
- `Health` — Medicine, clinic visits, fitness
- `Other` — Miscellaneous ungrouped expenses

## Derived Features (Feature Engineering)

During preprocessing into `Datasets/processed/`:

- **Calendar features:** `year`, `month`, `day`, `day_of_week`, `is_weekend`
- **Monthly aggregates (for forecasting & clustering):** total spend per month, transaction count, average transaction amount, category share (`category_spend / monthly_total`)
- **Text features (for classification):** lowercased, cleaned `Description` tokens encoded with TF-IDF

## Data Cleaning Rules

1. **Date parsing:** standardize all dates to ISO format (`YYYY-MM-DD`) and log/drop unparseable rows.
2. **Amount sanitization:** strip currency symbols (`₹`, `Rs.`), spaces, and thousands commas (`,`), then cast to `float`. Reject or flag negative/non-numeric entries unless explicitly modeled as refunds/income.
3. **Category normalization:** trim whitespace and normalize casing (e.g., `food`, `FOOD` -> `Food`).
4. **Missing values:** fill missing `Description` with empty string; route missing `Category` to the classifier or `Uncategorized`; drop rows missing both `Date` and `Amount`.
5. **Deduplication:** remove exact duplicate rows (`Date`, `Description`, `Category`, `Amount`).

## Dataset Organization

- `Datasets/raw/` — Original uploaded CSV/XLSX files (kept untouched)
- `Datasets/synthetic/` — Generated realistic student expense records (6–12+ months) for testing and model development
- `Datasets/processed/` — Cleaned outputs ready for SQL loading, EDA, and ML training

## Target SQL Table Schema (`transactions`)

```sql
CREATE TABLE transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    txn_date DATE NOT NULL,
    description TEXT,
    category TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    is_anomaly INTEGER DEFAULT 0,
    source_file TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

*(If running on PostgreSQL instead of SQLite, replace `INTEGER PRIMARY KEY AUTOINCREMENT` with `SERIAL PRIMARY KEY` or define the table declaratively in SQLAlchemy.)*
