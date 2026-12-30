# Coral Bay Insurance

A data and AI project for a **fictional** insurer in Trinidad: a data warehouse, claims
models and a Streamlit app. **All data is synthetic.**

## Main finding

**One small group of motor customers costs far more than it pays.** They are drivers under
25, with cars worth TT$250,000 or more, in Tunapuna-Piarco, San Juan-Laventille and Chaguanas.

| Per car, per year (2026) | Risk group | All other motor |
| --- | --- | --- |
| Expected claims cost | TT$48,240 | TT$4,236 |
| Premium paid | TT$29,213 | TT$6,733 |
| Expected cost ÷ premium | **1.65** | 0.63 |

The group grew nearly fivefold from 2024 to 2026. By 2026 it was 15% of motor premium but 29%
of claims cost.

![Model results page: the risk group had 386 claims in 2026, the first model expected 207, and the improved model expected 387](docs/images/model_results.png)

## How I found it

1. **Built a Poisson GLM** for how often people claim, using time insured as an offset.
2. **Challenged it with LightGBM**, which did better, so the GLM was missing something.
3. **Investigated the gap** and found the group. Its collision rate is about 2.5 times that of
   similar drivers in other regions.
4. **Added one term to the GLM.** It then beat LightGBM and stayed easy to explain.
5. **Added a Gamma GLM** for the cost of each claim. Multiplying the two gives the pure
   premium: the expected claims cost of insuring a car for a year.

Models learn from 2024-2025 and are scored on 2026. LightGBM's settings were chosen on 2025.

| Model | Error on 2026 (Poisson deviance, lower is better) | Expected claims for the risk group (actual: 386) |
| --- | --- | --- |
| Same rate for everyone | 0.41507 | 170 |
| GLM | 0.41334 | 207 |
| GLM + age × car value | 0.41211 | 272 |
| LightGBM | 0.41213 | 265 |
| **GLM + risk group** | **0.41053** | **387** |

## What to do about it

On the **Portfolio optimiser** page you say what you want: how many customers to keep, the biggest
increase allowed, and whether good customers may pay more. The computer then finds the most
profitable price for every car within those limits. Its answers are tested against trying 200
prices for each car.

| Motor profit per year (assuming expenses are 25% of premium) | |
| --- | --- |
| 2026, actual | −TT$7.3m |
| No change, expected | −TT$5.6m |
| **Best plan that keeps 97% of customers, expected** | **+TT$20.4m** |
| The same plan, if everyone offered an increase leaves | +TT$19.5m |
| Keep 90%, and let good customers pay up to 10% more, expected | +TT$28.4m |

By default only customers expected to lose money pay more. The last row looks better, but it is a
gamble. If the customers who accept an increase cost 10% more than expected, it makes TT$18.9m and
the first plan makes TT$19.1m. Over 1,000 simulated years that allow for such errors, it averages
TT$18.7m, against TT$19.5m.

![Portfolio optimiser page: the user asks to keep 97 in 100 customers, and the best plan makes TT$20.4 million by raising prices for 5 in every 100 cars](docs/images/portfolio_optimiser.png)

The page shows both figures side by side, and warns when a plan looks good only if our guesses are
right. Five steps explain the answer, and let you:

- **see who pays more and why**, and what keeping more customers costs
- **see how the computer found the loss-making group**, as a tree of yes-or-no questions learned
  from 2024-2025 and checked on 2026
- **watch the losses spread** on a map of Trinidad, year by year
- **see who pays for whom**: how much of the good clusters' profit goes to cover losses
- **read an underwriting statement** for each year and for your plan
- **watch 1,000 simulated years** build up, which allow for the estimates being wrong. The plan
  made a profit in 90% of them, against 41% for doing nothing
- **download the action list** of cars to reprice, with the customers to call first

Prefer to decide yourself? Switch to **I do** to build clusters from region, age, car value, gender,
marital status, income, occupation and vehicle use, see which could just be luck, and choose which to
reprice, stop or grow.

Map: © OpenStreetMap contributors, through geoBoundaries ([source and licence](docs/maps/README.md)).

There is also a [one-page summary for managers](docs/manager_summary.md).

### Seven optimisation methods

All with the same goal (keep 95% of customers), judged on the same 1,000 simulated years, in TT$ million:

| Method | Expected profit | 1,000-year average | Average of the worst 50 years |
| --- | --- | --- | --- |
| No change | −5.6 | −5.2 | −44.9 |
| **Most profit:** non-linear programming | 21.4 | 19.7 | −13.8 |
| **Safest in bad years:** tail risk management (CVaR) | 19.7 | 20.1 | −6.3 |
| **Balance:** a point on the efficient frontier (50 of 100) | 19.7 | 20.1 | −6.3 |
| **Chance limit:** at least a 90% chance of a profit | 20.2 | 19.6 | −6.9 |
| **Robust:** the best worst case over 24 ways to be wrong | 19.6 | 20.0 | −6.4 |
| **Lifetime value:** counts the client's other policies | 21.3 | 19.6 | −13.8 |
| **Client score:** do not renew the lowest scores | 19.4 | 19.8 | −6.5 |

There are really two answers here. Two methods only raise prices, and five let some of the worst risks
go, which halves the loss in bad years. One small group causes most of the loss, so the methods within
each kind agree. Letting clients go is a business and legal choice, not only a sum.

## Client scores

One row for each of 18,175 motor clients: claims each year, predicted claims next year, demographics,
lifetime value, cross-sell potential, a score from 0 to 100 and a suggestion.

- **It works on a year it had not seen.** Scored at the end of 2025, the worst fifth of clients cost
  TT$128 for every TT$100 of price in 2026, and the best two fifths TT$61.
- **A client's own past loss ratio does not predict the next year in this data**, so it counts for
  nothing unless you change the setting.
- Profitable clients are never suggested for removal, however low their score.

## Plan a trial

Nobody knows how many good customers would leave if prices went up, because prices have never been
raised. The **Plan a trial** page designs a fair test: three similar groups, chosen at random, whose
prices stay the same or go up by 5% or 10%. It works out how many customers are needed, how long it
takes, what it could cost and which result would change the decision.

- With 1,703 customers in each group, it would notice renewals falling by 4 in 100 about 8 times in 10.
- Extra claims matter more than customers leaving, and one year is too short to measure a small rise
  in claims. The page says so.

See the [trial plan](docs/trial_plan.md).

## Policy assistant

Ask what a motor, home or commercial property policy covers, in plain English. An AI answers using
only that policy's clauses, names the clause it used, and shows it. This is known as RAG
(retrieval-augmented generation).

- Plain code checks every answer. If the AI names a clause it was not given, or a number that is not
  in the clause, the answer is not shown.
- If the policy does not answer the question, it says so.
- On 16 questions kept back for testing, search alone put the right clause in its top five for 13.
  So the AI reads the whole policy when it is short, and it answered all 16 from the right clause. It
  also declined 4 questions the policies do not cover. This is a small test, and I wrote both the
  policies and the questions, so expect lower scores on real ones.
- The checks cannot catch a clause that is quoted correctly but misunderstood, so the clause is always
  shown beside the answer.

The policies in `docs/policies` are made up.

## Looking after the models

- The [model card](docs/model_card.md) says what the claims models are for, how well they work, their
  limits, and when to check them again.
- The **Model health** page compares each year with what the models expected, and marks every check OK,
  Watch or Act. In 2026 nothing needs action. Two checks say Watch: the risk group's share of cars has
  tripled, and 18% of the year's claims are still open.

## Limits

- The data generator has a problem planted in it on purpose, for the models to find. Real data
  would be messier.
- I found the group, and noticed that its first car value limit (TT$300,000) was too high,
  partly by looking at 2026, so its 2026 score is a little flattering. I chose the new limit by
  learning from 2024 and checking on 2025: the model expected 178 claims for the group in 2025,
  and there were 182.
- **Expenses, how many customers accept a higher price, and the cost of winning new ones are
  assumptions.** None are in the data. The page lets you change them all.
- The new prices are a signal, not final prices. Pricing by age and region needs a legal review,
  some 2026 claims are still open, and the model does not allow for rising claim costs.

## What's in the project

| Part | What it does |
| --- | --- |
| `src/coral_bay/generator` | Creates the synthetic customers, policies, vehicles and claims |
| `src/coral_bay/warehouse` | Builds a DuckDB warehouse (bronze, silver, gold) and runs quality checks |
| `src/coral_bay/risk` | Claim frequency, LightGBM, severity and pure premium models; repricing scenarios and simulation; model health check |
| `src/coral_bay/ai` | Turns a plain-English question into SQL, with guardrails; answers questions about policies |
| `streamlit_app.py`, `pages` | The app: executive overview, Ask the data, Model results, Price calculator, Portfolio optimiser, Policy assistant, Model health, Plan a trial, Client scores |
| `docs/data_model.md` | The tables and how they connect |

**Ask the data** lets an AI write SQL, so every query is checked first. It must be a single
read-only query on approved tables, and customer IDs are masked. The checks are tested against
attack queries.

## Run it

You need [uv](https://docs.astral.sh/uv/). On a Mac, LightGBM also needs
`brew install libomp`.

```bash
git clone https://github.com/majidgkhan/coral-bay-insurance.git
cd coral-bay-insurance
uv sync
uv run python -m coral_bay.generator.main     # create the data (under a minute)
uv run python -m coral_bay.warehouse.build    # build the warehouse
uv run streamlit run streamlit_app.py         # open the app
```

Only **Ask the data** and the **Policy assistant** need an API key. Put one of these in a file named `.env`, which git
ignores: `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` or `GITHUB_MODELS_TOKEN`.
Groq is the default. To use another, also set `LLM_PROVIDER` to `gemini`, `openrouter` or
`github`.

If there is no data yet, the app makes it on the first visit, in about a minute. That is how it runs on a
web host such as Streamlit Community Cloud. Without an AI key, every page works except the AI answers.

To see the model results in the terminal, or run the tests:

```bash
uv run python -m coral_bay.risk.boosting    # compare the frequency models
uv run python -m coral_bay.risk.severity    # claim cost and pure premium
uv run pytest
```
