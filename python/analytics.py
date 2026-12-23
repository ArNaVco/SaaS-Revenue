from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent.parent
out = root / "output"; out.mkdir(exist_ok=True)
df = pd.read_csv(root / "data/subscriptions.csv", parse_dates=["month"])
last = df.month.max()

# MRR, ARR and MRR movements
wide = df.pivot_table(index="customer_id", columns="month", values="mrr", aggfunc="sum").fillna(0)
prev = wide.shift(axis=1).fillna(0); diff = wide - prev
kpi = pd.DataFrame({
    "mrr": wide.sum(),
    "new": diff[(prev == 0) & (wide > 0)].sum(),
    "expansion": diff[(prev > 0) & (wide > 0) & (diff > 0)].sum(),
    "contraction": diff[(prev > 0) & (wide > 0) & (diff < 0)].sum(),
    "churned": diff[(prev > 0) & (wide == 0)].sum(),
    "logo_churn_pct": ((prev > 0) & (wide == 0)).sum() / (prev > 0).sum() * 100})
kpi["arr"] = kpi.mrr * 12

# Renewals: every month for monthly plans, every 12th month for annual
df = df.sort_values(["customer_id", "month"])
df["tenure"] = df.groupby("customer_id").cumcount() + 1
due = df[((df.billing == "Monthly") | (df.tenure % 12 == 0)) & (df.month < last)].copy()
active = set(zip(df.customer_id, df.month))
due["renewed"] = [(c, m + pd.offsets.MonthBegin()) in active for c, m in zip(due.customer_id, due.month)]
renewal = due.groupby(["billing", "plan"]).renewed.agg(["size", "mean"])

# Churn prediction: gone within 3 months? Train on the past, test on later months
end = df.groupby("customer_id").month.max()
final = df.customer_id.map(end)
df["churn_3m"] = ((final < last) & (final < df.month + pd.DateOffset(months=3))).astype(int)
df["annual"] = (df.billing == "Annual").astype(int)
df["to_renewal"] = np.where(df.annual == 1, (-df.tenure) % 12, 0)
feats = ["mrr", "seats", "tenure", "logins", "tickets", "annual", "to_renewal"]
train = df[df.month <= "2024-12-01"]
test = df[df.month.between("2025-04-01", "2025-09-01")]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[feats], train.churn_3m)
auc = roc_auc_score(test.churn_3m, model.predict_proba(test[feats])[:, 1])

now = df[df.month == last].copy()
now["churn_risk"] = model.predict_proba(now[feats])[:, 1]
now["mrr_at_risk"] = now.mrr * now.churn_risk

# CLV = monthly gross profit / monthly churn rate of the plan and billing group
MARGIN = .80   # assumption
exposed = df[df.month < last]
rate = (exposed.customer_id.map(end).eq(exposed.month)).groupby([exposed.plan, exposed.billing]).mean()
now["clv"] = [r.mrr * MARGIN * min(1 / max(rate[(r.plan, r.billing)], 1e-6), 60) for r in now.itertuples()]

# Behaviour segments
beh = ["mrr", "tenure", "logins", "tickets"]
now["cluster"] = KMeans(4, n_init=10, random_state=42).fit_predict(StandardScaler().fit_transform(now[beh]))
segments = now.groupby("cluster")[beh + ["churn_risk", "clv"]].mean()
segments["customers"] = now.cluster.value_counts()

# Forecast: average recent monthly change, tested against "no change"
def project(s, h): return s.iloc[-1] + s.diff().tail(6).mean() * np.arange(1, h + 1)
actual, past = kpi.mrr.iloc[-6:], kpi.mrr.iloc[:-6]
mape = lambda p: float((abs(actual - p) / actual).mean() * 100)
forecast = pd.DataFrame({"month": pd.date_range(last, periods=7, freq="MS")[1:],
                         "mrr": project(kpi.mrr, 6)})

kpi.rename_axis("month").to_csv(out / "monthly_kpis.csv")
renewal.to_csv(out / "renewals.csv")
segments.to_csv(out / "segments.csv")
forecast.to_csv(out / "forecast.csv", index=False)
now.sort_values("mrr_at_risk", ascending=False).to_csv(out / "customer_risk.csv", index=False)

fig, ax = plt.subplots(2, 1, figsize=(9, 7))
ax[0].plot(kpi.index, kpi.mrr, label="Actual")
ax[0].plot(forecast.month, forecast.mrr, "--", label="Forecast")
ax[0].set_title("Monthly recurring revenue"); ax[0].legend()
for col in ["new", "expansion", "contraction", "churned"]:
    ax[1].plot(kpi.index[1:], kpi[col][1:], label=col)
ax[1].set_title("MRR movements"); ax[1].legend()
plt.tight_layout(); plt.savefig(out / "revenue.png", dpi=130)

s = (f"MRR {kpi.mrr.iloc[-1]:,.0f} | ARR {kpi.arr.iloc[-1]:,.0f} | active {len(now)}\n"
     f"Churn AUC {auc:.3f} | MRR at risk (3 months) {now.mrr_at_risk.sum():,.0f}\n"
     f"Forecast MAPE {mape(project(past, 6)):.1f}% | no-change baseline {mape(past.iloc[-1]):.1f}%\n"
     f"{renewal.to_string()}")
(out / "summary.txt").write_text(s); print(s)
