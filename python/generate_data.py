"""Synthetic monthly subscription snapshots, 2023-2025."""
from pathlib import Path
import numpy as np, pandas as pd

rng = np.random.default_rng(7)
root = Path(__file__).resolve().parent.parent
months = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
price = {"Basic": 29, "Pro": 99, "Enterprise": 399}
plans = list(price)
rows = []
for c in range(1, 2501):
    start = int(rng.integers(0, len(months)))
    plan = str(rng.choice(plans, p=[.55, .35, .10]))
    billing = str(rng.choice(["Monthly", "Annual"], p=[.65, .35]))
    region = str(rng.choice(["India", "North America", "Europe"], p=[.3, .45, .25]))
    seats, health = int(rng.integers(1, 8)), rng.beta(4, 2)
    for t, m in enumerate(months[start:], 1):
        health = float(np.clip(health + rng.normal(-.005, .08), .02, 1))
        logins, tickets = int(rng.poisson(30 * health)), int(rng.poisson(2.5 * (1 - health)))
        rows.append((c, m.date(), plan, billing, region, seats, price[plan] * seats, logins, tickets))
        renews = billing == "Monthly" or t % 12 == 0
        risk = .01 + .25 * (1 - health) ** 2 + .015 * tickets
        if billing == "Annual": risk *= 3          # one decision covers a year
        if renews and rng.random() < risk: break
        if renews and rng.random() < .04 * health:
            seats += int(rng.integers(1, 3))
        elif renews and rng.random() < .02 and seats > 1:
            seats -= 1
cols = "customer_id month plan billing region seats mrr logins tickets".split()
pd.DataFrame(rows, columns=cols).to_csv(root / "data/subscriptions.csv", index=False)
print(len(rows), "rows")
