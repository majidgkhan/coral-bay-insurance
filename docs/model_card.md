# Model card: motor claims cost

*Coral Bay Insurance is fictional and all data is synthetic. Figures were last updated in December
2026. The Model health page in the app shows the latest results.*

## What it does

It estimates what a motor customer's claims will cost in a year, before expenses and profit. It has
three parts, multiplied together:

| Part | Question | Method |
| --- | --- | --- |
| Frequency | How often will they claim? | Poisson GLM |
| Share that cost something | How many claims are not declined? | Average of past claims |
| Severity | How much does a claim cost? | Gamma GLM |

GLMs were chosen because each effect can be read and explained. LightGBM, a more complex model, was
tested and did not do better.

## What it uses

- **Used:** driver age, car value, region, vehicle use, time insured, and whether the customer is in
  the risk group (under 25, car worth TT$250,000 or more, in three regions).
- **Not used:** gender, marital status, income and occupation. In this data they made no difference
  that could not be luck, and some raise legal questions.
- **Learned from:** claims in 2024 and 2025. **Tested on:** 2026.

## What it is for

- **Use it to** find groups that are priced too low, compare plans, and give a first view of a fair
  price.
- **Do not use it to** set final prices without review, decide or refuse a claim, refuse a customer
  automatically, or price home or commercial property.

## How well it works

| In 2026 | For every 100 expected | Status |
| --- | --- | --- |
| Number of claims | 99.2 | OK |
| Cost of claims | 101.2 | OK |
| Risk group: number of claims | 99.7 | OK |
| Risk group: cost of claims | 92.8 | OK |
| Everyone else: cost of claims | 104.9 | OK: under the limit of 105, and could be luck |

It is good at totals for large groups. It cannot say who will have an accident: that is mostly luck, so
the error for single customers is only about 1% lower than using one average for all.

## Known limits

1. **Costs are creeping up.** Ordinary customers cost 4.9% more than expected in 2026, and their average
   claim costs about 5% more than in 2024. That could still be luck, but the model does not allow for
   rising repair costs, so prices based on it may be a little low.
2. **2026 is not final.** 18% of its claims are still open, and their cost is an estimate.
3. **The risk group was found by a person.** Part of its definition was noticed with 2026 in view, so its
   2026 result is a little flattering. 2027 will be the first fully fair test.
4. **The risk group has tripled**, from 1.3% of cars to 3.8%. The model still predicts it well, but a
   mistake about this group now matters more.
5. **Fairness.** Age and region affect the estimate. Region can stand in for other things about people,
   such as income or background. Legal must review this before it affects prices.

## When to check it

| When | What to do |
| --- | --- |
| Every three months | Run the health check |
| A check says **Watch** | Find out why, and write down the reason |
| A check says **Act** | Stop using the model for new prices until it is reviewed |
| Every year | Learn again from the latest finished years, and test on a year it has not seen |
| Prices, cover or the type of customer change | Check it straight away |

A gap counts only if it is too big to be luck. Then 5% means Watch and 10% means Act, and Act needs
stronger proof. These limits are proposals for management to agree.

The check is not perfect. In 90 made-up years where nothing was wrong, it said Act once and
Watch 16 times. With one year of claims it can miss a rise in costs of less than about 7%, because a gap that
small could be luck.

## Who is responsible

| Role | Name |
| --- | --- |
| Owner of the model | To be named |
| Independent reviewer | To be named |
| Approval for use in pricing | Not given. This is a practice project |
