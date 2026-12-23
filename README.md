# SaaS Revenue, Churn and Subscription Analytics
Synthetic data. Results show the method, not a real company.

## Run
    pip install pandas numpy scikit-learn matplotlib
    python python/generate_data.py
    python python/analytics.py
    createdb saas && psql -d saas -f sql/analysis.sql

## Power BI
Import data/subscriptions.csv and output/*.csv, add powerbi/measures.dax one measure at a time.
Pages: Revenue (MRR, ARR, movements, forecast), Retention (churn, renewals), Risk (customer list, segments).

## Definitions and assumptions
- ARR = MRR x 12. Churn = customer no longer active the following month.
- Churn model: logistic regression; trained to Dec 2024, tested Apr-Sep 2025.
- CLV: 80% gross margin, plan/billing churn rate, lifetime capped at 60 months, no discounting.
