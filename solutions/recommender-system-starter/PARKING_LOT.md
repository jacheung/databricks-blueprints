# Parking Lot

Items deferred for future work. Reference these before starting new sessions on this project.

---

## 1 — Temporal Train/Test Split

**What:** Replace the current random 80/20 split with a temporal split — train on the earliest 80% of each user's orders, test on the most recent 20%. More realistic evaluation that simulates predicting what a user will buy next.

**Why deferred:** Changes the data distribution for notebooks 01 and 02 — their Hit@K baselines will shift. Worth doing as a deliberate re-baselining exercise, not bundled with other changes.

**Entry point:** `00_data_preparation.ipynb` Cell 5 — replace `randomSplit([0.8, 0.2], seed=42)` with a window-function-based temporal split using `order_timestamp` (now available on the cleaned dataset).
