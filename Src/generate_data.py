from pathlib import Path
import random
import numpy as np
import pandas as pd

# Reproducible randomness
SEED = 42
rng = np.random.default_rng(SEED)
py_rng = random.Random(SEED)

# Category -> (sample descriptions, typical min/max amount in INR, relative weight)
CATEGORIES = {
    "Food": (
        ["Canteen lunch", "Dinner mess", "Chai and samosa", "Swiggy order", "Grocery store", "Cafe coffee", "Breakfast poha", "Snacks"],
        40, 450, 0.38,
    ),
    "Travel": (
        ["Bus pass recharge", "Metro card topup", "Auto rickshaw", "Cab ride", "Fuel petrol", "Local train ticket"],
        25, 350, 0.18,
    ),
    "Shopping": (
        ["Online jacket order", "T-shirt purchase", "Amazon accessories", "Shoes", "Backpack", "Personal care items"],
        250, 1800, 0.12,
    ),
    "Education": (
        ["Notebook and pens", "Photocopy printout", "Reference textbook", "Online course fee", "Lab record book"],
        30, 900, 0.10,
    ),
    "Entertainment": (
        ["Movie ticket", "OTT subscription", "Gaming topup", "Friends outing", "Concert pass"],
        100, 800, 0.10,
    ),
    "Health": (
        ["Pharmacy medicine", "Clinic visit", "Protein snacks", "Gym supplement"],
        60, 700, 0.05,
    ),
    "Other": (
        ["Laundry", "Haircut", "Gift for friend", "Miscellaneous item", "Courier charges"],
        50, 500, 0.07,
    ),
}

# Monthly recurring bills
RECURRING_BILLS = [
    ("Hostel / room rent", 5500, 1),
    ("Mobile recharge", 299, 5),
    ("WiFi broadband bill", 600, 10),
]

# Slight monthly multiplier (higher during fest/exam/holiday months)
SEASONALITY = {1: 1.0, 2: 0.95, 3: 1.05, 4: 1.0, 5: 0.9, 6: 0.95, 7: 1.0, 8: 1.05, 9: 1.1, 10: 1.25, 11: 1.2, 12: 1.15}

cat_names = list(CATEGORIES.keys())
cat_weights = np.array([CATEGORIES[c][3] for c in cat_names])

rows = []
for month in range(1, 13):
    # Monthly recurring bills
    for desc, amt, day in RECURRING_BILLS:
        rows.append({
            "Date": f"2026-{month:02d}-{day:02d}",
            "Description": desc,
            "Category": "Bills",
            "Amount": float(amt),
        })

    # Random daily transactions (~40–55 per month)
    n_txns = int(rng.integers(40, 56))
    days_in_month = pd.Period(f"2026-{month:02d}").days_in_month
    mult = SEASONALITY[month]

    for _ in range(n_txns):
        cat = rng.choice(cat_names, p=cat_weights)
        descs, low, high, _ = CATEGORIES[cat]
        day = int(rng.integers(1, days_in_month + 1))
        amount = round(float(rng.uniform(low, high) * mult), -1)  # nearest ₹10
        rows.append({
            "Date": f"2026-{month:02d}-{day:02d}",
            "Description": py_rng.choice(descs),
            "Category": cat,
            "Amount": max(10.0, amount),
        })

# Inject 8 realistic unusually high transactions (anomalies)
anomalies = [
    ("2026-02-14", "Emergency phone repair", "Other", 4800),
    ("2026-04-09", "Smartphone upgrade", "Shopping", 14500),
    ("2026-06-21", "Flight ticket home", "Travel", 6200),
    ("2026-08-18", "Exam semester fee", "Education", 8500),
    ("2026-10-25", "Festival clothes shopping", "Shopping", 5400),
    ("2026-11-11", "Birthday party dinner", "Food", 3800),
    ("2026-11-29", "Laptop SSD upgrade", "Shopping", 7200),
    ("2026-12-19", "Year-end trip booking", "Travel", 9100),
]
for d, desc, cat, amt in anomalies:
    rows.append({"Date": d, "Description": desc, "Category": cat, "Amount": float(amt)})

df = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)

# --- Inject light real-world messiness for our cleaning script to fix ---
# 1. Mixed date format on ~10 rows
date_idx = rng.choice(df.index, size=10, replace=False)
df.loc[date_idx, "Date"] = pd.to_datetime(df.loc[date_idx, "Date"]).dt.strftime("%d %b %Y")

# 2. Currency symbols & commas on ~12 Amount cells (turns column into mixed object/str)
df["Amount"] = df["Amount"].astype(object)
amt_idx = rng.choice(df.index, size=12, replace=False)
df.loc[amt_idx, "Amount"] = [f"₹{float(v):,.0f}" for v in df.loc[amt_idx, "Amount"]]

# 3. Lowercase / padded Category labels on ~15 rows
cat_idx = rng.choice(df.index, size=15, replace=False)
df.loc[cat_idx, "Category"] = df.loc[cat_idx, "Category"].str.lower() + " "

# 4. Missing Category on 10 non-Bills rows (good test for auto-categorization!)
non_bills = df[df["Category"].str.strip().str.lower() != "bills"].index
miss_idx = rng.choice(non_bills, size=10, replace=False)
df.loc[miss_idx, "Category"] = np.nan

# 5. Add 6 duplicate rows
dups = df.sample(n=6, random_state=SEED)
df = pd.concat([df, dups], ignore_index=True)

# Save to Datasets/synthetic/
out_path = Path("Datasets") / "synthetic" / "student_expenses_raw.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False, encoding="utf-8")

print(f"Saved {len(df)} rows to {out_path}")
print("\nSample rows:")
print(df.head(8))
print("\nMissing values:")
print(df.isna().sum())