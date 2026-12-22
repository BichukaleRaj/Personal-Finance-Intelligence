from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    case,
    create_engine,
    delete,
    func,
    insert,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

# Project paths (works from any working directory)
ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "finance.db"
CLEAN_CSV = ROOT_DIR / "Datasets" / "processed" / "student_transactions_clean.csv"

# Defaults to SQLite (built into Python). To switch to MySQL later, set DATABASE_URL:
# e.g. mysql+pymysql://root:password@localhost:3306/finance_intelligence
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")

engine = create_engine(DATABASE_URL, future=True)


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("amount >= 0", name="ck_amount_non_negative"),
        CheckConstraint(
            "transaction_type IN ('Income', 'Expense')",
            name="ck_valid_transaction_type",
        ),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    student_id: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    transaction_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(String, nullable=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    transaction_type: Mapped[str] = mapped_column(String(10), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    payment_method: Mapped[str] = mapped_column(String(20), nullable=False)
    account_type: Mapped[str] = mapped_column(String(20), nullable=False)
    is_recurring: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_essential: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_planned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_anomaly: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    source_file: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.current_timestamp()
    )


def init_db() -> None:
    """Create database tables if they don't exist yet."""
    Base.metadata.create_all(engine)


def load_csv_to_db(csv_path: Path = CLEAN_CSV, replace_existing: bool = True) -> int:
    """Bulk-load a cleaned transactions CSV into SQLite (idempotent by source_file)."""
    init_db()
    df = pd.read_csv(csv_path)
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("Uncategorized").astype(str).str.strip()
    parsed_dates = pd.to_datetime(df["transaction_date"]).dt.date

    source_name = csv_path.name
    payload = [
        {
            "transaction_id": str(row.transaction_id),
            "student_id": str(row.student_id),
            "transaction_date": txn_date,
            "description": row.description,
            "amount": float(row.amount),
            "transaction_type": str(row.transaction_type),
            "category": row.category,
            "payment_method": str(row.payment_method),
            "account_type": str(row.account_type),
            "is_recurring": bool(row.is_recurring),
            "is_essential": bool(row.is_essential),
            "is_planned": bool(row.is_planned),
            "source_file": source_name,
        }
        for row, txn_date in zip(df.itertuples(index=False), parsed_dates)
    ]

    with Session(engine) as session:
        if replace_existing:
            session.execute(
                delete(Transaction).where(Transaction.source_file == source_name)
            )
        session.execute(insert(Transaction), payload)
        session.commit()

    return len(payload)


def get_monthly_summary(student_id: str | None = None) -> pd.DataFrame:
    """Monthly Income, Expense, and Net savings across all students (or one student)."""
    # MySQL equivalent: DATE_FORMAT(transaction_date, '%Y-%m')
    month_expr = func.strftime("%Y-%m", Transaction.transaction_date).label("year_month")
    income_sum = func.sum(
        case((Transaction.transaction_type == "Income", Transaction.amount), else_=0.0)
    )
    expense_sum = func.sum(
        case((Transaction.transaction_type == "Expense", Transaction.amount), else_=0.0)
    )

    stmt = select(
        month_expr,
        func.count(Transaction.id).label("txn_count"),
        func.round(income_sum, 2).label("total_income"),
        func.round(expense_sum, 2).label("total_expense"),
        func.round(income_sum - expense_sum, 2).label("net_balance"),
    )
    if student_id:
        stmt = stmt.where(Transaction.student_id == student_id)

    stmt = stmt.group_by(month_expr).order_by(month_expr)
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_category_totals(txn_type: str = "Expense") -> pd.DataFrame:
    """Count, total, and average spend per category for Income or Expense."""
    stmt = (
        select(
            Transaction.category,
            func.count(Transaction.id).label("txn_count"),
            func.round(func.sum(Transaction.amount), 2).label("total_amount"),
            func.round(func.avg(Transaction.amount), 2).label("avg_amount"),
        )
        .where(Transaction.transaction_type == txn_type)
        .group_by(Transaction.category)
        .order_by(func.sum(Transaction.amount).desc())
    )
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_student_summary() -> pd.DataFrame:
    """Per-student Income, Expense, Net balance, and transaction count."""
    income_sum = func.sum(
        case((Transaction.transaction_type == "Income", Transaction.amount), else_=0.0)
    )
    expense_sum = func.sum(
        case((Transaction.transaction_type == "Expense", Transaction.amount), else_=0.0)
    )
    stmt = (
        select(
            Transaction.student_id,
            func.count(Transaction.id).label("txn_count"),
            func.round(income_sum, 2).label("total_income"),
            func.round(expense_sum, 2).label("total_expense"),
            func.round(income_sum - expense_sum, 2).label("net_balance"),
        )
        .group_by(Transaction.student_id)
        .order_by(Transaction.student_id)
    )
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


def get_top_expenses(limit: int = 10) -> pd.DataFrame:
    """Highest individual Expense transactions."""
    stmt = (
        select(
            Transaction.transaction_id,
            Transaction.student_id,
            Transaction.transaction_date,
            Transaction.description,
            Transaction.category,
            Transaction.amount,
        )
        .where(Transaction.transaction_type == "Expense")
        .order_by(Transaction.amount.desc())
        .limit(limit)
    )
    with engine.connect() as conn:
        return pd.read_sql(stmt, conn)


if __name__ == "__main__":
    count = load_csv_to_db()
    print(f"Loaded {count:,} rows into {DB_PATH}\n")

    print("=== First 6 Monthly Totals (INR) ===")
    print(get_monthly_summary().head(6).to_string(index=False), "\n")

    print("=== Expense Category Totals (INR) ===")
    print(get_category_totals("Expense").to_string(index=False), "\n")

    print("=== First 6 Students (INR) ===")
    print(get_student_summary().head(6).to_string(index=False), "\n")

    print("=== Top 10 Expenses (INR) ===")
    print(get_top_expenses(10).to_string(index=False))