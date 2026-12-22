from pathlib import Path
import pandas as pd

RAW_PATH = Path("Datasets") / "synthetic" / "student_transactions_raw.csv"
OUT_PATH = Path("Datasets") / "processed" / "student_transactions_clean.csv"


def normalize_bool(series: pd.Series) -> pd.Series:
    """Safely convert bool/text/int flags (True/False, 'true', 1/0) to bool."""
    if pd.api.types.is_bool_dtype(series):
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False})
        .fillna(False)
        .astype(bool)
    )


def clean_transactions(raw_path: Path = RAW_PATH, out_path: Path = OUT_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    raw_count = len(df)
    print(f"Loaded {raw_count:,} raw rows x {len(df.columns)} columns from {raw_path}")
    print("Raw missing values:\n", df.isna().sum(), "\n")

    # 1. Trim string IDs and text description
    df["transaction_id"] = df["transaction_id"].astype(str).str.strip()
    df["student_id"] = df["student_id"].astype(str).str.strip()
    df["description"] = df["description"].fillna("").astype(str).str.strip()

    # 2. Standardize mixed date formats -> datetime (dayfirst handles DD-MM-YYYY uploads too)
    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"].astype(str).str.strip(),
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    bad_dates = int(df["transaction_date"].isna().sum())
    if bad_dates:
        df = df.dropna(subset=["transaction_date"])

    # 3. Clean Amount: strip ₹, Rs., commas, whitespace -> float (>= 0)
    raw_amt = df["amount"].astype(str)
    dirty_amt_count = int(raw_amt.str.contains(r"[^\d.]", regex=True).sum())
    df["amount"] = (
        raw_amt.str.replace("₹", "", regex=False)
        .str.replace("Rs.", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    bad_amounts = int((df["amount"].isna() | (df["amount"] < 0)).sum())
    df = df.dropna(subset=["amount"])
    df = df[df["amount"] >= 0]

    # 4. Normalize categorical columns
    df["transaction_type"] = df["transaction_type"].astype(str).str.strip().str.title()
    invalid_types = int((~df["transaction_type"].isin(["Income", "Expense"])).sum())
    df = df[df["transaction_type"].isin(["Income", "Expense"])]

    missing_cat = int(df["category"].isna().sum())
    df["category"] = (
        df["category"]
        .fillna("Uncategorized")
        .astype(str)
        .str.strip()
        .str.title()
    )

    # Keep "UPI" uppercase (str.title() alone would turn it into "Upi")
    df["payment_method"] = (
        df["payment_method"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Upi": "UPI"})
    )
    df["account_type"] = df["account_type"].astype(str).str.strip().str.title()

    # 5. Clean boolean flags
    for col in ("is_recurring", "is_essential", "is_planned"):
        df[col] = normalize_bool(df[col])

    # 6. Drop duplicate transactions AFTER normalizing values
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["transaction_id"]).copy()
    dups_removed = before_dedup - len(df)

    # 7. Feature engineering: calendar columns (uses day_of_week, no deprecation warning)
    df["year"] = df["transaction_date"].dt.year
    df["month"] = df["transaction_date"].dt.month
    df["year_month"] = df["transaction_date"].dt.to_period("M").astype(str)
    df["day"] = df["transaction_date"].dt.day
    df["day_of_week"] = df["transaction_date"].dt.day_name()
    df["is_weekend"] = (df["transaction_date"].dt.day_of_week >= 5).astype(int)

    # Sort chronologically and format date cleanly as YYYY-MM-DD
    df = df.sort_values(["transaction_date", "student_id", "transaction_id"]).reset_index(drop=True)
    df["transaction_date"] = df["transaction_date"].dt.strftime("%Y-%m-%d")

    # 8. Save cleaned CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    # 9. Summary report
    income_total = df.loc[df["transaction_type"] == "Income", "amount"].sum()
    expense_total = df.loc[df["transaction_type"] == "Expense", "amount"].sum()

    print("=== CLEANING SUMMARY ===")
    print(f"Bad dates dropped                   : {bad_dates}")
    print(f"Amounts with symbols/commas cleaned : {dirty_amt_count}")
    print(f"Invalid/negative amounts dropped    : {bad_amounts}")
    print(f"Invalid transaction_type dropped    : {invalid_types}")
    print(f"Missing categories -> Uncategorized : {missing_cat}")
    print(f"Duplicate transaction_ids removed   : {dups_removed}")
    print(f"Final clean rows saved              : {len(df):,} (removed {raw_count - len(df):,})")
    print(f"Output path                         : {out_path}\n")

    print("=== FINANCIAL SANITY CHECK (INR) ===")
    print(f"Total Income   : ₹{income_total:,.2f}")
    print(f"Total Expense  : ₹{expense_total:,.2f}")
    print(f"Net Balance    : ₹{income_total - expense_total:,.2f}\n")

    print("Payment methods:")
    print(df["payment_method"].value_counts(), "\n")

    print("Top categories:")
    print(df["category"].value_counts())
    return df


if __name__ == "__main__":
    clean_transactions()