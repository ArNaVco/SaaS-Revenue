-- PostgreSQL. Run from project root: psql -d saas -f sql/analysis.sql
DROP TABLE IF EXISTS subs;
CREATE TABLE subs (customer_id INT, month DATE, plan TEXT, billing TEXT, region TEXT,
  seats INT, mrr NUMERIC, logins INT, tickets INT, PRIMARY KEY (customer_id, month));
\copy subs FROM 'data/subscriptions.csv' CSV HEADER

-- MRR and ARR
SELECT month, SUM(mrr) AS mrr, SUM(mrr)*12 AS arr FROM subs GROUP BY 1 ORDER BY 1;

-- Logo and revenue churn by month lost
WITH x AS (SELECT s.month + INTERVAL '1 month' AS month, s.mrr, (n.customer_id IS NULL) AS lost
  FROM subs s LEFT JOIN subs n ON n.customer_id = s.customer_id
   AND n.month = s.month + INTERVAL '1 month'
  WHERE s.month < (SELECT MAX(month) FROM subs))
SELECT month::date, ROUND(100.0*AVG(lost::int),2) AS logo_churn_pct,
  ROUND(100*SUM(mrr) FILTER (WHERE lost)/SUM(mrr),2) AS revenue_churn_pct
FROM x GROUP BY 1 ORDER BY 1;

-- 12-month net revenue retention
SELECT a.month + INTERVAL '12 months' AS month,
  ROUND(100*SUM(COALESCE(b.mrr,0))/SUM(a.mrr),1) AS nrr_pct
FROM subs a LEFT JOIN subs b ON b.customer_id = a.customer_id
  AND b.month = a.month + INTERVAL '12 months'
WHERE a.month + INTERVAL '12 months' <= (SELECT MAX(month) FROM subs)
GROUP BY 1 ORDER BY 1;
