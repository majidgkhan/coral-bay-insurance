# Coral Bay Insurance: data model

Coral Bay Insurance is a fictional mid-sized insurer in Trinidad. All data is synthetic.

## Scope

| Item | Value |
| --- | --- |
| Years | 2024–2026 |
| New and renewed policies | About 25,000 a year. The first terms start in 2023, so a full book is in force on 1 January 2024 (about 97,000 terms in total) |
| Lines of business | Motor (80%), home (15%), commercial property (5%) |
| Regions | Trinidad's 14 regional corporations and municipalities |
| Renewal rate | About 80% of policies renew each year |

## Tables

| Table | One row = | Primary key | Foreign keys |
| --- | --- | --- | --- |
| agents | one agent or broker | agent_id | none |
| customers | one policyholder | customer_id | none |
| policies | one policy term | policy_id | customer_id, agent_id, property_id, renewal_of |
| vehicles | one vehicle | vehicle_id | customer_id (owner) |
| policy_vehicles | one vehicle on one policy | policy_id + vehicle_id | policy_id, vehicle_id |
| properties | one insured building | property_id | customer_id (owner) |
| claims | one claim | claim_id | policy_id, vehicle_id (motor only) |
| payments | one premium payment | payment_id | policy_id |

## Diagram

```mermaid
erDiagram
  AGENTS ||--o{ POLICIES : sells
  CUSTOMERS ||--o{ POLICIES : holds
  POLICIES ||--o{ POLICY_VEHICLES : covers
  VEHICLES ||--o{ POLICY_VEHICLES : "is covered by"
  PROPERTIES ||--o{ POLICIES : "is insured by"
  POLICIES ||--o{ CLAIMS : has
  VEHICLES ||--o{ CLAIMS : "involved in"
  POLICIES ||--o{ PAYMENTS : receives
```

## Columns

**agents:** agent_id, name, branch_region, channel (agent, broker, direct)

**customers:** customer_id, date_of_birth, gender, marital_status, occupation, income_band (monthly, TT$), years_licensed, region, customer_since

**policies:** policy_id, renewal_of (previous term, blank for new business), customer_id, agent_id, line_of_business, property_id (home and commercial only), start_date, end_date, annual_premium, status as at 31 Dec 2026 (active, renewed, lapsed, cancelled)

**vehicles:** vehicle_id, customer_id (owner), make, model, body_type, year, vehicle_value (TT$, as at 2024), usage (private, commercial)

**policy_vehicles:** policy_id, vehicle_id, sum_insured, premium_share

**properties:** property_id, customer_id (owner), property_type (home, commercial property), region, construction (concrete, mixed, wood), flood_zone (low, medium, high), sum_insured

**claims:** claim_id, policy_id, vehicle_id (motor only), loss_date, report_date, cause (collision, theft, windscreen, fire, storm, burglary, flood), amount_claimed, amount_paid (blank while open), status as at 31 Dec 2026 (open, paid, declined). Only losses from 1 January 2024 are included.

**payments:** payment_id, policy_id, payment_date, amount, method (cash, card, bank transfer). Annual plans pay once; monthly plans pay 12 times. Only payments from 1 January 2024 are included.

## Patterns built into the data

The data contains a main business problem and some decoys. The analytics and the AI agent must find the real cause without being told what it is. The full answer is kept in a separate file so it can be used to score the analysis.

- A rate change in 2025
- Seasonal weather effects
- Unusual claim patterns linked to some agents