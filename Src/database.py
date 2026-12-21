from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    delete,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

# Project paths (works no matter which folder you run the script from)
ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "finance.db"
CLEAN_CSV = ROOT_DIR / "Datasets" / "processed" / "student_expenses_clean.csv"

# Uses SQLite by default. To switch to MySQL later, set DATABASE_URL in your environment:
# e.g. mysql+pymysql://root:password@localhost:3306/finance_intelligence
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")

engine = create_engine(DATABASE_URL, future=True)


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("amount >= 0", name="ck_transactions_amount_non_negative"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    txn_date: Mapped[date] = mapped_column(Date, nullable=False)
    description: Mapped[str | None] = mapped_column(String, nullable=True)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    is_anomaly: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    source_file: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.current_timestamp()
    )


def init_db() -> None:
    """Create database tables if they don't exist yet."""
    Base.metadata.create_all(engine)


def load_csv_to_db(csv_path: Path = CLEAN_CSV, replace_existing: bool = True) -> int:
    """Load a cleaned expenses CSV into the transactions table."""
    init_db()
    df = pd.read_csv(csv_path)
    df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    df["Category"] = df["Category"].fillna("Uncategorized").astype(str).str.strip()
    df["txn_date"] = pd.to_datetime(df["Date"]).dt.date

    source_name = csv_path.name
    records = [
        Transaction(
            txn_date=row.txn_date,
            description=row.Description,
            category=row.Category,
            amount=float(row.Amount),
            source_file=source_name,
        )
        for row in df.itertuples(index=False)
    ]

    with Session(engine) as session:
        if replace_existing:
            # Prevents duplicate inserts if you run this script more than once
            session.execute(
                delete(Transaction).where(Transaction.source_file == source_name)
            )
        session.add_all(records)
        session.commit()

    return len(records)


def get_monthly_totals() -> pd.DataFrame:
    """Total spend & transaction count per month."""
    # Note: MySQL uses DATE_FORMAT(txn_date, '%Y-%m'); SQLite uses strftime('%Y-%m', txn_date)
    month_expr = func.strftime("%Y-%m", Transaction.txn_date).label("year_month")
    stmt = (
        select(
            month_expr,
            func.count(Transaction.id).label("txn_count"),
            func.round(func.sum(Transaction.amount), 2).label("total_spend"),
        )
        .group_by(month_expr)
        .order_by(month_expr)
    )
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_category_totals() -> pd.DataFrame:
    """Total & average spend per category."""
    stmt = (
        select(
            Transaction.category,
            func.count(Transaction.id).label("txn_count"),
            func.round(func.sum(Transaction.amount), 2).label("total_spend"),
            func.round(func.avg(Transaction.amount), 2).label("avg_spend"),
        )
        .group_by(Transaction.category)
        .order_by(func.sum(Transaction.amount).desc())
    )
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_top_expenses(limit: int = 5) -> pd.DataFrame:
    """Highest individual transactions."""
    stmt = (
        select(
            Transaction.txn_date,
            Transaction.description,
            Transaction.category,
            Transaction.amount,
        )
        .order_by(Transaction.amount.desc())
        .limit(limit)
    )
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


if __name__ == "__main__":
    count = load_csv_to_db()
    print(f"Loaded {count} rows into {DB_PATH}\n")

    print("=== Monthly Totals (INR) ===")
    print(get_monthly_totals().to_string(index=False), "\n")

    print("=== Category Totals (INR) ===")
    print(get_category_totals().to_string(index=False), "\n")

    print("=== Top 5 Expenses (INR) ===")
    print(get_top_expenses().to_string(index=False))