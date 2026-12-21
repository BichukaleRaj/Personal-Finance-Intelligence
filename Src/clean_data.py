from pathlib import Path
import pandas as pd

RAW_PATH = Path("Datasets") / "synthetic" / "student_expenses_raw.csv"
OUT_PATH = Path("Datasets") / "processed" / "student_expenses_clean.csv"


def clean_expenses(raw_path: Path = RAW_PATH, out_path: Path = OUT_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    print(f"Loaded {len(df)} raw rows from {raw_path}")
    print("Raw dtypes:\n", df.dtypes, "\n")
    print("Raw missing values:\n", df.isna().sum(), "\n")

    # 1. Standardize mixed date formats -> YYYY-MM-DD
    # Note: format="mixed" handles rows like "2026-01-05" AND "05 Jan 2026" together
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="mixed", errors="coerce")
    bad_dates = int(df["Date"].isna().sum())
    if bad_dates:
        print(f"Dropping {bad_dates} rows with unparseable dates")
        df = df.dropna(subset=["Date"])

    # 2. Clean Amount (strip ₹, Rs., commas, whitespace -> float)
    raw_amount = df["Amount"].astype(str)
    dirty_amt_count = int(raw_amount.str.contains(r"[^\d.]", regex=True).sum())
    df["Amount"] = (
        raw_amount
        .str.replace("₹", "", regex=False)
        .str.replace("Rs.", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    bad_amounts = int(df["Amount"].isna().sum())
    if bad_amounts:
        print(f"Dropping {bad_amounts} rows with invalid amounts")
        df = df.dropna(subset=["Amount"])
    # Reject negative amounts
    neg_count = int((df["Amount"] < 0).sum())
    if neg_count:
        print(f"Dropping {neg_count} rows with negative amounts")
        df = df[df["Amount"] >= 0]

    # 3. Clean Description
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()

    # 4. Normalize Category casing & handle missing values
    missing_cat = int(df["Category"].isna().sum())
    df["Category"] = (
        df["Category"]
        .fillna("Uncategorized")
        .astype(str)
        .str.strip()
        .str.title()
    )

    # 5. Drop exact duplicates AFTER normalizing values
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Date", "Description", "Category", "Amount"]).copy()
    dups_removed = before_dedup - len(df)

    # 6. Feature engineering: calendar columns
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["year_month"] = df["Date"].dt.to_period("M").astype(str)
    df["day"] = df["Date"].dt.day
    df["day_of_week"] = df["Date"].dt.day_name()
    df["is_weekend"] = (df["Date"].dt.dayofweek >= 5).astype(int)

    # Sort chronologically and format Date cleanly as YYYY-MM-DD
    df = df.sort_values("Date").reset_index(drop=True)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    # Save cleaned CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    # Summary report
    print("=== CLEANING SUMMARY ===")
    print(f"Amounts with symbols/commas cleaned : {dirty_amt_count}")
    print(f"Missing categories -> Uncategorized : {missing_cat}")
    print(f"Exact duplicates removed            : {dups_removed}")
    print(f"Final clean rows saved              : {len(df)}")
    print(f"Output path                         : {out_path}\n")

    print("Unique categories:")
    print(df["Category"].value_counts(), "\n")

    print("Monthly spending summary (INR):")
    print(df.groupby("year_month")["Amount"].agg(["count", "sum", "mean"]).round(2))
    return df


if __name__ == "__main__":
    clean_expenses()