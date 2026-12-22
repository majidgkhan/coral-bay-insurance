-- Motor loss ratio by calendar year: incurred claims / earned premium
WITH years AS (SELECT * FROM (VALUES (2024), (2025), (2026)) t(y)),
motor AS (SELECT * FROM 'data/raw/policies.parquet' WHERE line_of_business = 'motor'),
earned AS (
    SELECT y, SUM(annual_premium * GREATEST(0, date_diff('day',
        GREATEST(start_date, make_date(y, 1, 1)),
        LEAST(end_date, make_date(y + 1, 1, 1)))) / 365.25) AS earned_premium
    FROM motor, years GROUP BY y
),
incurred AS (
    SELECT YEAR(c.loss_date) AS y, SUM(COALESCE(c.amount_paid, c.amount_claimed)) AS incurred
    FROM 'data/raw/claims.parquet' c JOIN motor USING (policy_id) GROUP BY 1
)
SELECT y AS year, ROUND(earned_premium) AS earned_premium, ROUND(incurred) AS incurred,
       ROUND(incurred / earned_premium * 100, 1) AS loss_ratio_pct
FROM earned JOIN incurred USING (y) ORDER BY y
