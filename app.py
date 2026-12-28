# Keep app.py in the same folder as the CSV files, then:
#   pip install streamlit pandas numpy xgboost scikit-learn
#   streamlit run app.py
import numpy as np, pandas as pd, streamlit as st
from xgboost import XGBRegressor

st.set_page_config(page_title="Shop Demand & Inventory", layout="wide")
st.title("Shop Demand Forecast & Inventory")
st.caption("Demo running on synthetic sample data")

def read(name, dates):
    return pd.read_csv(name, parse_dates=dates)

FEATS = ["pid", "lag1", "lag7", "avg28", "dow", "month_start", "festival"]

@st.cache_resource
def train_model(x, y):
    model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.03,
                         random_state=42, n_jobs=1)
    model.fit(x, y)
    return model

@st.cache_data
def run(review_days):
    sales, cal = read("sales.csv", ["date"]), read("calendar.csv", ["date"])
    out, stock = read("stockouts.csv", ["date"]), read("stock.csv", ["expiry_date"])
    prods, buys = read("products.csv", []), read("purchases.csv", ["order_date"])

    today = sales.date.max()
    wide = sales.pivot_table(index="date", columns="product", values="quantity", aggfunc="sum")
    wide = wide.reindex(pd.date_range(sales.date.min(), today)).fillna(0).rename_axis("date")
    names = list(wide.columns)
    fest = set(cal[cal.festival_period.notna()].date)

    df = wide.reset_index().melt(id_vars="date", var_name="product", value_name="qty")
    g = df.groupby("product")["qty"]
    df["lag1"], df["lag7"] = g.shift(1), g.shift(7)
    df["avg28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    df["pid"] = df["product"].map(names.index)
    df["dow"] = df.date.dt.day_of_week
    df["month_start"] = (df.date.dt.day <= 7).astype(int)
    df["festival"] = df.date.isin(fest).astype(int)
    df = df.merge(out.assign(stockout=1), on=["date", "product"], how="left")
    train = df[df.stockout.isna()].dropna(subset=["avg28"])
    model = train_model(train[FEATS], train.qty)
    resid = (train.qty - model.predict(train[FEATS])).groupby(train["product"]).std()

    rows, future = [], {}
    for p in prods.itertuples():
        days = int(p.delivery_days) + review_days
        hist, preds = list(wide[p.product]), []
        for i in range(1, days + 1):          # each prediction feeds the next day
            d = today + pd.Timedelta(days=i)
            x = [names.index(p.product), hist[-1], hist[-7], np.mean(hist[-28:]),
                 d.dayofweek, int(d.day <= 7), int(d in fest)]
            y = max(float(model.predict(pd.DataFrame([x], columns=FEATS))[0]), 0)
            preds.append(y); hist.append(y)
        future[p.product] = pd.Series(preds, index=pd.date_range(today + pd.Timedelta(days=1), periods=days))

        usable, expiring = 0, 0       # earliest expiry is sold first
        for b in stock[stock["product"] == p.product].sort_values("expiry_date").itertuples():
            left = (b.expiry_date - today).days - 1
            sellable = max(sum(preds[:max(left, 0)]) - usable, 0) if left < days else b.current_stock
            use = min(b.current_stock, sellable)
            usable += use; expiring += b.current_stock - use
        pending = buys[(buys["product"] == p.product) & buys.received_date.isna()].quantity.sum()
        safety = 1.65 * resid[p.product] * np.sqrt(days)
        order = int(np.ceil(max(sum(preds) + safety - usable - pending, 0)))
        rows.append([p.product, p.category, days, round(sum(preds)), round(safety),
                     int(usable), int(pending), int(expiring), order, round(order * p.cost_price)])
    cols = ["Product", "Category", "Days covered", "Forecast demand", "Safety stock",
            "Usable stock", "On the way", "May expire", "Order now", "Order cost (₹)"]
    return pd.DataFrame(rows, columns=cols), wide, future, today

review = st.sidebar.slider("Days between orders", 1, 7, 2)
table, wide, future, today = run(review)
cat = st.sidebar.selectbox("Category", ["All"] + sorted(table.Category.unique()))
view = table if cat == "All" else table[table.Category == cat]

a, b, c = st.columns(3)
a.metric("Products to reorder", int((view["Order now"] > 0).sum()))
b.metric("Order cost", f"₹{view['Order cost (₹)'].sum():,.0f}")
c.metric("Units that may expire", int(view["May expire"].sum()))

st.subheader(f"Reorder list (data up to {today:%d %b %Y})")
todo = view[view["Order now"] > 0]
st.dataframe(todo, hide_index=True)
st.download_button("Download reorder list", todo.to_csv(index=False), "reorder.csv")

st.subheader("Product forecast")
name = st.selectbox("Product", view.Product)
st.line_chart(pd.DataFrame({"Sold": wide[name].tail(60), "Forecast": future[name]}))
