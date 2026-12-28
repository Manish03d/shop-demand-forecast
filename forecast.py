# Run inside the shop_data folder:  pip install pandas xgboost matplotlib
import pandas as pd, matplotlib.pyplot as plt
from xgboost import XGBRegressor

sales = pd.read_csv("sales.csv", parse_dates=["date"])
cal = pd.read_csv("calendar.csv", parse_dates=["date"])
out = pd.read_csv("stockouts.csv", parse_dates=["date"])

# one row per product per day (days with no sale become 0)
wide = sales.pivot_table(index="date", columns="product", values="quantity", aggfunc="sum")
wide = wide.reindex(cal["date"]).fillna(0)
wide[["Milk 500ml", "Sugar 1kg"]].plot(figsize=(12, 4)); plt.savefig("sales_plot.png")
df = wide.reset_index().melt(id_vars="date", var_name="product", value_name="qty")

# features: only information known the day before
g = df.groupby("product")["qty"]
df["lag1"] = g.shift(1)
df["lag7"] = g.shift(7)
df["avg28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
df = df.merge(cal, on="date")
df["dow"] = df["date"].dt.day_of_week
df["festival"] = df["festival_period"].notna().astype(int)
df["pid"] = df["product"].astype("category").cat.codes
df = df.merge(out.assign(stockout=1), on=["date", "product"], how="left").dropna(subset=["avg28"])

feats = ["pid", "lag1", "lag7", "avg28", "dow", "is_month_start", "festival"]
train = df[(df.date < "2026-10-01") & df.stockout.isna()]
test = df[(df.date >= "2026-10-01") & df.stockout.isna()].copy()

model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.03, random_state=42)
model.fit(train[feats], train["qty"])
test["forecast"] = model.predict(test[feats]).clip(0)

def wape(pred):  # total error as % of total sales, lower is better
    return 100 * (test.qty - pred).abs().sum() / test.qty.sum()

print(f"Baseline (same day last week): {wape(test.lag7):.1f}%")
print(f"XGBoost: {wape(test.forecast):.1f}%")
test[["date", "product", "qty", "forecast"]].round({"qty": 1, "forecast": 1}).to_csv("predictions.csv", index=False)
