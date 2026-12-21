# ML Models & Approach

This project covers four complementary machine learning and statistical tasks. For each task, we start with a simple, interpretable baseline and compare it against a more capable model.

> **Status:** Model designs are finalized below; training runs and actual evaluation metrics will be filled in here once notebooks in `Notebooks/` and scripts in `Src/` are executed.

## Task Summary

| # | Task | Problem Type | Baseline | Candidate Models | Primary Metrics |
| --- | --- | --- | --- | --- | --- |
| 1 | Expense Classification | Multiclass Classification | Keyword / rule-based lookup | TF-IDF + Multinomial Naive Bayes, Logistic Regression, Random Forest | Accuracy, Macro Precision/Recall/F1, Confusion Matrix |
| 2 | Spending Prediction | Regression / Forecasting | Moving average / Linear Regression | Linear Regression, Random Forest Regressor | MAE, RMSE, R² Score |
| 3 | Anomaly Detection | Unsupervised Outlier Detection | IQR (`Q3 + 1.5 × IQR`) per category | Z-score, Isolation Forest | Outlier count/rate, manual sanity check on top flagged rows |
| 4 | Spending Segmentation | Unsupervised Clustering | Rule-based spend tiers | K-Means Clustering (with `StandardScaler`) | Elbow curve (inertia), Silhouette Score |

---

## 1. Expense Classification

- **Goal:** Predict `Category` from a transaction's `Description` (and optionally `Amount` / day-of-week features).
- **Pipeline:** Text cleaning -> `TfidfVectorizer` -> classifier (`Naive Bayes`, `Logistic Regression`, or `Random Forest`).
- **Evaluation:** Stratified train/test split; inspect the confusion matrix to catch overlapping categories (e.g., `Food` vs. `Entertainment` on cafe outings).

## 2. Spending Prediction

- **Goal:** Forecast next month's total spending (and optionally per-category spending).
- **Features:** Previous months' total spending (lag features), rolling averages, month index, transaction count, and category shares.
- **Evaluation:** Use a **time-ordered split** (train on earlier months, test on later months) — never a random split — to avoid data leakage.
- **Note on data size:** With fewer than ~12 months of data, Linear Regression or simple rolling averages often outperform Random Forest because trees cannot extrapolate beyond observed ranges.

## 3. Anomaly Detection

- **Goal:** Flag unusually high transactions (e.g., a sudden `₹4,500` shopping spike compared to a student's typical `₹150–₹900` purchases).
- **Approach:**
  - **IQR / Z-score** computed globally and *within each category* (so a normal monthly rent bill isn't falsely flagged alongside coffee purchases).
  - **Isolation Forest** combining `Amount`, category encoding, and date features to spot multivariate anomalies.

## 4. Spending Segmentation (K-Means)

- **Goal:** Group weekly or monthly spending profiles (or student personas in synthetic multi-student data) into interpretable clusters such as *Essentials-focused*, *Balanced*, or *High-discretionary*.
- **Preprocessing:** Scale all numeric features with `StandardScaler` before fitting K-Means (distance-based clustering is sensitive to scale).
- **Choosing `k`:** Compare inertia (Elbow method) and Silhouette Score across `k = 2..6`.

## Model Persistence

Trained pipelines are saved to `Models/` using `joblib` (e.g., `Models/classifier.pkl`, `Models/forecaster.pkl`). These binary files are excluded from Git via `.gitignore` so the repository stays lightweight.

## Results Log (To Be Updated)

| Task | Best Model | Key Metric(s) | Dataset / Split | Date |
| --- | --- | --- | --- | --- |
| Classification | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Prediction | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Anomaly Detection | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Segmentation | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
