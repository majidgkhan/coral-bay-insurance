-- Silver: cleaned, typed and deduplicated copies of the bronze tables.
-- QUALIFY keeps the latest loaded row for each key, so a re-load never creates duplicates.

CREATE OR REPLACE TABLE silver.agents AS
SELECT agent_id, trim(name) AS name, branch_region, channel
FROM bronze.agents
QUALIFY row_number() OVER (PARTITION BY agent_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.customers AS
SELECT customer_id, CAST(date_of_birth AS DATE) AS date_of_birth, gender, marital_status,
       occupation, income_band, CAST(years_licensed AS INTEGER) AS years_licensed, region,
       CAST(customer_since AS DATE) AS customer_since
FROM bronze.customers
QUALIFY row_number() OVER (PARTITION BY customer_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.vehicles AS
SELECT vehicle_id, customer_id, make, model, body_type, CAST(year AS INTEGER) AS year,
       CAST(vehicle_value AS DECIMAL(12, 2)) AS vehicle_value, usage
FROM bronze.vehicles
QUALIFY row_number() OVER (PARTITION BY vehicle_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.policies AS
SELECT policy_id, renewal_of, customer_id, agent_id, line_of_business, property_id,
       CAST(start_date AS DATE) AS start_date, CAST(end_date AS DATE) AS end_date,
       CAST(annual_premium AS DECIMAL(12, 2)) AS annual_premium, status
FROM bronze.policies
QUALIFY row_number() OVER (PARTITION BY policy_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.policy_vehicles AS
SELECT policy_id, vehicle_id, CAST(sum_insured AS DECIMAL(12, 2)) AS sum_insured,
       CAST(premium_share AS DECIMAL(12, 2)) AS premium_share
FROM bronze.policy_vehicles
QUALIFY row_number() OVER (PARTITION BY policy_id, vehicle_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.properties AS
SELECT property_id, customer_id, property_type, region, construction, flood_zone,
       CAST(sum_insured AS DECIMAL(14, 2)) AS sum_insured
FROM bronze.properties
QUALIFY row_number() OVER (PARTITION BY property_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.claims AS
SELECT claim_id, policy_id, vehicle_id, CAST(loss_date AS DATE) AS loss_date,
       CAST(report_date AS DATE) AS report_date, cause,
       CAST(amount_claimed AS DECIMAL(14, 2)) AS amount_claimed,
       CAST(amount_paid AS DECIMAL(14, 2)) AS amount_paid, status
FROM bronze.claims
QUALIFY row_number() OVER (PARTITION BY claim_id ORDER BY _loaded_at DESC) = 1;

CREATE OR REPLACE TABLE silver.payments AS
SELECT payment_id, policy_id, CAST(payment_date AS DATE) AS payment_date,
       CAST(amount AS DECIMAL(12, 2)) AS amount, method
FROM bronze.payments
QUALIFY row_number() OVER (PARTITION BY payment_id ORDER BY _loaded_at DESC) = 1;
