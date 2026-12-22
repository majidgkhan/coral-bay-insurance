-- Gold: a star schema for analysis, dashboards and the AI analyst.
-- Facts hold numbers; dimensions describe them. Full dates of birth stay in silver (data minimisation).

CREATE OR REPLACE TABLE gold.dim_date AS
SELECT CAST(d AS DATE) AS date, year(d) AS year, quarter(d) AS quarter, month(d) AS month,
       monthname(d) AS month_name, strftime(d, '%Y-%m') AS year_month
FROM range(DATE '2023-01-01', DATE '2028-01-01', INTERVAL 1 DAY) t(d);

CREATE OR REPLACE TABLE gold.dim_customer AS
SELECT customer_id, year(date_of_birth) AS birth_year, gender, marital_status, occupation,
       income_band, years_licensed, region, customer_since
FROM silver.customers;

CREATE OR REPLACE TABLE gold.dim_agent AS
SELECT agent_id, name, branch_region, channel FROM silver.agents;

CREATE OR REPLACE TABLE gold.dim_vehicle AS
SELECT vehicle_id, customer_id, make, model, body_type, year AS model_year, vehicle_value, usage
FROM silver.vehicles;

CREATE OR REPLACE TABLE gold.dim_policy AS
SELECT p.policy_id, p.renewal_of, p.renewal_of IS NULL AS is_new_business, p.customer_id,
       p.agent_id, p.line_of_business, p.property_id, pr.flood_zone, pr.construction,
       p.start_date, p.end_date, p.annual_premium, p.status
FROM silver.policies p
LEFT JOIN silver.properties pr USING (property_id);

-- Earned premium: one row per policy (per vehicle for motor) per calendar year of cover
CREATE OR REPLACE TABLE gold.fact_premiums AS
WITH lines AS (
    SELECT p.policy_id, pv.vehicle_id, p.customer_id, p.line_of_business, p.start_date, p.end_date,
           pv.premium_share AS premium, pv.sum_insured
    FROM silver.policies p JOIN silver.policy_vehicles pv USING (policy_id)
    UNION ALL
    SELECT p.policy_id, NULL, p.customer_id, p.line_of_business, p.start_date, p.end_date,
           p.annual_premium, pr.sum_insured
    FROM silver.policies p JOIN silver.properties pr USING (property_id)
),
years AS (SELECT range AS year FROM range(2023, 2028))
SELECT l.policy_id, l.vehicle_id, l.customer_id, l.line_of_business, y.year,
       l.sum_insured,
       date_diff('year', c.date_of_birth, l.start_date)
           - CASE WHEN strftime(l.start_date, '%m%d') < strftime(c.date_of_birth, '%m%d') THEN 1 ELSE 0 END
           AS driver_age_at_start,
       -- share of a one-year term that fell in this calendar year (a cancelled term stops at its end date)
       date_diff('day', greatest(l.start_date, make_date(y.year, 1, 1)),
                        least(l.end_date, make_date(y.year + 1, 1, 1)))
           / date_diff('day', l.start_date, l.start_date + INTERVAL 1 YEAR) AS earned_exposure,
       l.premium * date_diff('day', greatest(l.start_date, make_date(y.year, 1, 1)),
                                    least(l.end_date, make_date(y.year + 1, 1, 1)))
           / date_diff('day', l.start_date, l.start_date + INTERVAL 1 YEAR) AS earned_premium
FROM lines l
JOIN years y ON l.start_date < make_date(y.year + 1, 1, 1) AND l.end_date > make_date(y.year, 1, 1)
JOIN silver.customers c USING (customer_id);

CREATE OR REPLACE TABLE gold.fact_claims AS
SELECT c.claim_id, c.policy_id, c.vehicle_id, p.customer_id, p.agent_id, p.line_of_business,
       c.loss_date, year(c.loss_date) AS loss_year, c.report_date,
       date_diff('day', c.loss_date, c.report_date) AS report_lag_days,
       date_diff('day', p.start_date, c.loss_date) AS days_since_policy_start,
       c.cause, c.amount_claimed, c.amount_paid,
       CASE c.status WHEN 'open' THEN c.amount_claimed ELSE coalesce(c.amount_paid, 0) END AS incurred,
       c.status
FROM silver.claims c JOIN silver.policies p USING (policy_id);

-- Metric definition used everywhere: loss ratio = incurred claims / earned premium, by line and year
CREATE OR REPLACE VIEW gold.loss_ratio_by_line_year AS
WITH prem AS (SELECT line_of_business, year, sum(earned_premium) AS earned_premium
              FROM gold.fact_premiums GROUP BY ALL),
     clm AS (SELECT line_of_business, loss_year AS year, count(*) AS claims, sum(incurred) AS incurred
             FROM gold.fact_claims GROUP BY ALL)
SELECT line_of_business, year, round(earned_premium, 2) AS earned_premium,
       coalesce(claims, 0) AS claims, round(coalesce(incurred, 0), 2) AS incurred,
       round(coalesce(incurred, 0) / earned_premium, 4) AS loss_ratio
FROM prem LEFT JOIN clm USING (line_of_business, year)
WHERE year BETWEEN 2024 AND 2026
ORDER BY line_of_business, year;
