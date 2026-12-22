from pathlib import Path
import random
import numpy as np
import pandas as pd

# =========================================================
# 1. REPRODUCIBILITY & DATASET SCOPE
# =========================================================
SEED = 42
rng = np.random.default_rng(SEED)
py_rng = random.Random(SEED)

N_STUDENTS = 20          # 20 students across 3 spending personas
START_MONTH = "2025-01"  # 24 full months (2025-01 to 2026-12)
N_MONTHS = 24
MONTHS = pd.period_range(start=START_MONTH, periods=N_MONTHS, freq="M")

# Toggle to True to inject messy dates/amounts/casing/nulls/duplicates
# so your cleaning script & classifier can be tested realistically.
ADD_MESSINESS = True

OUT_PATH = Path("Datasets") / "synthetic" / "student_transactions_raw.csv"

COLUMN_ORDER = [
    "transaction_id",
    "student_id",
    "transaction_date",
    "description",
    "amount",
    "transaction_type",
    "category",
    "payment_method",
    "account_type",
    "is_recurring",
    "is_essential",
    "is_planned",
]

# =========================================================
# 2. STUDENT PERSONAS & SEASONALITY
# =========================================================
PERSONAS = {
    "frugal": {
        "allowance_range": (8000, 11000),
        "rent_range": (3500, 5000),
        "spend_mult": 0.75,
        "txns_per_month": (28, 38),
        "weights": {
            "Food": 0.42, "Transport": 0.22, "Shopping": 0.06,
            "Education": 0.14, "Entertainment": 0.05, "Health": 0.06, "Other": 0.05,
        },
    },
    "balanced": {
        "allowance_range": (12000, 16000),
        "rent_range": (5000, 7000),
        "spend_mult": 1.00,
        "txns_per_month": (34, 46),
        "weights": {
            "Food": 0.36, "Transport": 0.18, "Shopping": 0.12,
            "Education": 0.11, "Entertainment": 0.11, "Health": 0.06, "Other": 0.06,
        },
    },
    "big_spender": {
        "allowance_range": (18000, 26000),
        "rent_range": (7500, 11000),
        "spend_mult": 1.45,
        "txns_per_month": (42, 58),
        "weights": {
            "Food": 0.28, "Transport": 0.12, "Shopping": 0.24,
            "Education": 0.07, "Entertainment": 0.18, "Health": 0.04, "Other": 0.07,
        },
    },
}

# Monthly spending multiplier (higher during fests/exams/holidays)
SEASONALITY = {
    1: 1.00, 2: 0.95, 3: 1.05, 4: 1.00, 5: 0.90, 6: 0.95,
    7: 1.00, 8: 1.05, 9: 1.10, 10: 1.25, 11: 1.20, 12: 1.15,
}

# =========================================================
# 3. EXPENSE & BILL TEMPLATES
# =========================================================
# Format: category -> (list of descriptions, min_amt, max_amt)
EXPENSE_CATEGORIES = {
    "Food": (
        [
            "Canteen lunch", "Mess dinner", "Breakfast poha", "Chai and samosa",
            "Local grocery store", "Swiggy food order", "Zomato biryani",
            "Cafe coffee", "Pizza hangout", "Fruit & milk shop", "Late night snacks",
        ],
        30, 500,
    ),
    "Transport": (
        [
            "Bus pass recharge", "Metro card topup", "Auto rickshaw",
            "Uber cab ride", "Ola bike ride", "Petrol fuel", "Local train ticket",
        ],
        20, 400,
    ),
    "Shopping": (
        [
            "Amazon accessories", "Myntra t-shirt", "Flipkart order",
            "Online jacket", "Sneakers purchase", "Backpack", "Personal care items",
        ],
        250, 2200,
    ),
    "Education": (
        [
            "Notebook and pens", "Photocopy printout", "Reference textbook",
            "Online course fee", "Lab record book", "Exam stationery", "Library fine",
        ],
        30, 1000,
    ),
    "Entertainment": (
        [
            "Movie ticket", "OTT subscription", "Gaming topup",
            "Friends outing", "Concert pass", "Bowling night", "Music app plan",
        ],
        100, 900,
    ),
    "Health": (
        [
            "Pharmacy medicine", "Clinic consultation", "Protein snacks",
            "Gym monthly fee", "Dental checkup", "First aid supplies",
        ],
        60, 850,
    ),
    "Other": (
        [
            "Laundry service", "Haircut salon", "Gift for friend",
            "Courier charges", "Room cleaning supplies", "Miscellaneous spend",
        ],
        50, 600,
    ),
}

# Essential / planned keywords for realistic boolean flags
ESSENTIAL_FOOD_WORDS = ("canteen", "mess", "breakfast", "grocery", "fruit")
PLANNED_TRANSPORT_WORDS = ("bus pass", "metro card", "local train")

# =========================================================
# 4. HELPER: REALISTIC PAYMENT METHOD & ACCOUNT TYPE
# =========================================================
def pick_payment_and_account(category: str) -> tuple[str, str]:
    """Return a logically consistent (payment_method, account_type) pair."""
    if category in {"Rent", "Pocket Money", "Scholarship", "Part-Time Job"}:
        method = py_rng.choices(["Bank", "UPI"], weights=[0.7, 0.3], k=1)[0]
        return method, "Bank"

    if category == "Bills":
        method = py_rng.choices(["UPI", "Bank", "Card"], weights=[0.6, 0.25, 0.15], k=1)[0]
        account = "Wallet" if (method == "UPI" and py_rng.random() < 0.25) else "Bank"
        return method, account

    if category in {"Food", "Transport"}:
        method = py_rng.choices(["UPI", "Cash", "Card"], weights=[0.65, 0.30, 0.05], k=1)[0]
    elif category == "Shopping":
        method = py_rng.choices(["UPI", "Card", "Cash"], weights=[0.50, 0.40, 0.10], k=1)[0]
    else:
        method = py_rng.choices(["UPI", "Cash", "Card", "Bank"], weights=[0.55, 0.20, 0.15, 0.10], k=1)[0]

    if method == "Cash":
        return "Cash", "Cash"
    if method == "UPI":
        account = "Wallet" if py_rng.random() < 0.25 else "Bank"
        return "UPI", account
    return method, "Bank"


def pick_expense_flags(category: str, desc: str) -> tuple[bool, bool]:
    """Return (is_essential, is_planned) for a variable expense."""
    d = desc.lower()
    if category == "Food":
        is_essential = any(w in d for w in ESSENTIAL_FOOD_WORDS)
        is_planned = is_essential or (py_rng.random() < 0.25)
    elif category == "Transport":
        is_essential = py_rng.random() < 0.80
        is_planned = any(w in d for w in PLANNED_TRANSPORT_WORDS) or (py_rng.random() < 0.35)
    elif category == "Education":
        is_essential = True
        is_planned = py_rng.random() < 0.85
    elif category == "Health":
        is_essential = True
        is_planned = py_rng.random() < 0.30
    elif category == "Shopping":
        is_essential = False
        is_planned = py_rng.random() < 0.35
    elif category == "Entertainment":
        is_essential = False
        is_planned = py_rng.random() < 0.45
    else:  # Other
        is_essential = False
        is_planned = py_rng.random() < 0.25
    return is_essential, is_planned


# =========================================================
# 5. ASSIGN PERSONAS & GENERATE TRANSACTIONS
# =========================================================
persona_names = list(PERSONAS.keys())
students = []
for i in range(1, N_STUDENTS + 1):
    student_id = f"STU_{i:03d}"
    persona_name = persona_names[(i - 1) % len(persona_names)]
    cfg = PERSONAS[persona_name]
    students.append({
        "student_id": student_id,
        "persona": persona_name,
        "monthly_allowance": round(float(rng.uniform(*cfg["allowance_range"])), -2),
        "monthly_rent": round(float(rng.uniform(*cfg["rent_range"])), -2),
        "has_part_time": py_rng.random() < 0.35,
        "part_time_income": round(float(rng.uniform(2500, 6000)), -2),
        "mobile_bill": py_rng.choice([239.0, 299.0, 349.0]),
        "wifi_bill": py_rng.choice([499.0, 599.0, 699.0]),
    })

rows = []

for stu in students:
    sid = stu["student_id"]
    cfg = PERSONAS[stu["persona"]]
    cat_names = list(cfg["weights"].keys())
    cat_weights = np.array([cfg["weights"][c] for c in cat_names])

    for period in MONTHS:
        year = period.year
        month = period.month
        days_in_month = period.days_in_month
        mult = SEASONALITY[month]

        # --- A. Monthly recurring Income: Pocket Money ---
        pay, acc = pick_payment_and_account("Pocket Money")
        rows.append({
            "student_id": sid,
            "transaction_date": f"{year}-{month:02d}-01",
            "description": "Monthly family allowance",
            "amount": stu["monthly_allowance"],
            "transaction_type": "Income",
            "category": "Pocket Money",
            "payment_method": pay,
            "account_type": acc,
            "is_recurring": True,
            "is_essential": True,
            "is_planned": True,
        })

        # --- B. Optional recurring Income: Part-Time Job ---
        if stu["has_part_time"]:
            pay, acc = pick_payment_and_account("Part-Time Job")
            rows.append({
                "student_id": sid,
                "transaction_date": f"{year}-{month:02d}-05",
                "description": py_rng.choice(["Tutoring stipend", "Freelance payout", "Lab assistant pay"]),
                "amount": stu["part_time_income"],
                "transaction_type": "Income",
                "category": "Part-Time Job",
                "payment_method": pay,
                "account_type": acc,
                "is_recurring": True,
                "is_essential": False,
                "is_planned": True,
            })

        # --- C. Occasional Income: Scholarship / Gift / Refund ---
        if month in (1, 7) and py_rng.random() < 0.25:
            pay, acc = pick_payment_and_account("Scholarship")
            rows.append({
                "student_id": sid,
                "transaction_date": f"{year}-{month:02d}-{int(rng.integers(10, 25)):02d}",
                "description": "Semester merit scholarship",
                "amount": round(float(rng.uniform(5000, 15000)), -2),
                "transaction_type": "Income",
                "category": "Scholarship",
                "payment_method": pay,
                "account_type": acc,
                "is_recurring": False,
                "is_essential": True,
                "is_planned": True,
            })

        if py_rng.random() < 0.20:
            pay, acc = pick_payment_and_account("Gift / Refund")
            rows.append({
                "student_id": sid,
                "transaction_date": f"{year}-{month:02d}-{int(rng.integers(1, days_in_month + 1)):02d}",
                "description": py_rng.choice(["Cashback refund", "Festival gift from relatives", "Order return refund"]),
                "amount": max(50.0, round(float(rng.uniform(100, 1500)), -1)),
                "transaction_type": "Income",
                "category": "Gift / Refund",
                "payment_method": pay,
                "account_type": acc,
                "is_recurring": False,
                "is_essential": False,
                "is_planned": False,
            })

        # --- D. Recurring Monthly Expenses: Rent & Bills ---
        pay, acc = pick_payment_and_account("Rent")
        rows.append({
            "student_id": sid,
            "transaction_date": f"{year}-{month:02d}-02",
            "description": "Hostel / PG room rent",
            "amount": stu["monthly_rent"],
            "transaction_type": "Expense",
            "category": "Rent",
            "payment_method": pay,
            "account_type": acc,
            "is_recurring": True,
            "is_essential": True,
            "is_planned": True,
        })

        for b_desc, b_amt, b_day in [
            ("Mobile recharge plan", stu["mobile_bill"], 6),
            ("WiFi broadband bill", stu["wifi_bill"], 10),
        ]:
            pay, acc = pick_payment_and_account("Bills")
            rows.append({
                "student_id": sid,
                "transaction_date": f"{year}-{month:02d}-{b_day:02d}",
                "description": b_desc,
                "amount": b_amt,
                "transaction_type": "Expense",
                "category": "Bills",
                "payment_method": pay,
                "account_type": acc,
                "is_recurring": True,
                "is_essential": True,
                "is_planned": True,
            })

        # --- E. Random Daily Variable Expenses ---
        n_txns = int(rng.integers(*cfg["txns_per_month"]))
        for _ in range(n_txns):
            cat = str(rng.choice(cat_names, p=cat_weights))
            descs, low, high = EXPENSE_CATEGORIES[cat]
            desc = py_rng.choice(descs)
            day = int(rng.integers(1, days_in_month + 1))
            amount = max(10.0, round(float(rng.uniform(low, high) * cfg["spend_mult"] * mult), -1))
            pay, acc = pick_payment_and_account(cat)
            is_ess, is_plan = pick_expense_flags(cat, desc)

            rows.append({
                "student_id": sid,
                "transaction_date": f"{year}-{month:02d}-{day:02d}",
                "description": desc,
                "amount": amount,
                "transaction_type": "Expense",
                "category": cat,
                "payment_method": pay,
                "account_type": acc,
                "is_recurring": False,
                "is_essential": is_ess,
                "is_planned": is_plan,
            })

# =========================================================
# 6. INJECT REALISTIC ANOMALIES (UNUSUAL SPIKES)
# =========================================================
anomaly_templates = [
    ("Emergency phone screen repair", "Other", 4500, 7500, True),
    ("Smartphone upgrade", "Shopping", 14000, 28000, False),
    ("Urgent flight ticket home", "Transport", 5500, 9500, True),
    ("Laptop SSD & RAM upgrade", "Shopping", 6000, 11000, False),
    ("Semester exam fee spike", "Education", 6500, 12000, True),
    ("Hospital clinic emergency", "Health", 4000, 9000, True),
    ("Birthday group dinner", "Food", 3000, 6000, False),
    ("Festival clothes shopping", "Shopping", 4500, 9500, False),
]

for _ in range(25):
    stu = py_rng.choice(students)
    period = py_rng.choice(list(MONTHS))
    day = int(rng.integers(1, period.days_in_month + 1))
    desc, cat, low, high, is_ess = py_rng.choice(anomaly_templates)
    pay, acc = pick_payment_and_account(cat)
    rows.append({
        "student_id": stu["student_id"],
        "transaction_date": f"{period.year}-{period.month:02d}-{day:02d}",
        "description": desc,
        "amount": round(float(rng.uniform(low, high)), -2),
        "transaction_type": "Expense",
        "category": cat,
        "payment_method": pay,
        "account_type": acc,
        "is_recurring": False,
        "is_essential": is_ess,
        "is_planned": False,
    })

# =========================================================
# 7. BUILD DATAFRAME, SORT & ASSIGN UNIQUE TRANSACTION IDS
# =========================================================
df = pd.DataFrame(rows).sort_values(["transaction_date", "student_id"]).reset_index(drop=True)
df.insert(0, "transaction_id", [f"TXN_{i:05d}" for i in range(1, len(df) + 1)])
df = df[COLUMN_ORDER]

# =========================================================
# 8. OPTIONAL: INJECT LIGHT REAL-WORLD MESSINESS
# =========================================================
if ADD_MESSINESS:
    # 1. Mixed date formats on 30 rows
    df["transaction_date"] = df["transaction_date"].astype(object)
    date_idx = rng.choice(df.index, size=30, replace=False)
    df.loc[date_idx, "transaction_date"] = pd.to_datetime(
        df.loc[date_idx, "transaction_date"]
    ).dt.strftime("%d %b %Y")

    # 2. Currency symbols & commas on 40 amounts
    df["amount"] = df["amount"].astype(object)
    amt_idx = rng.choice(df.index, size=40, replace=False)
    df.loc[amt_idx, "amount"] = [f"₹{float(v):,.0f}" for v in df.loc[amt_idx, "amount"]]

    # 3. Lowercase / trailing whitespace on 40 categories
    cat_idx = rng.choice(df.index, size=40, replace=False)
    df.loc[cat_idx, "category"] = df.loc[cat_idx, "category"].str.lower() + " "

    # 4. Missing categories on 35 variable Expense rows (tests auto-classifier!)
    eligible = df[
        (df["transaction_type"] == "Expense")
        & (~df["category"].str.strip().str.lower().isin(["rent", "bills"]))
    ].index
    miss_idx = rng.choice(eligible, size=35, replace=False)
    df.loc[miss_idx, "category"] = np.nan

    # 5. Append 20 exact duplicate rows
    dups = df.sample(n=20, random_state=SEED)
    df = pd.concat([df, dups], ignore_index=True)

# =========================================================
# 9. SAVE & PRINT SUMMARY CHECKS
# =========================================================
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_PATH, index=False, encoding="utf-8")

print(f"Saved {len(df):,} rows x {len(df.columns)} columns -> {OUT_PATH}\n")
print("Transaction type breakdown:")
print(df["transaction_type"].value_counts(), "\n")
print("Missing values:")
print(df.isna().sum(), "\n")
print("Sample rows:")
print(df.head(6).to_string(index=False))