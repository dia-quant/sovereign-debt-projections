# Crisis model results

Score: chance that external debt distress starts within three years, using data to 2025. A statistical score, not a rating or a forecast of default.

## Highest scores now

| country | score | main reasons | signs missing |
|---|---|---|---|
| Sudan | 63% | existing arrears, high inflation, weak growth | 1 |
| Argentina | 45% | existing arrears, high inflation, low reserves | 0 |
| Bolivia | 31% | low reserves, weak growth, high inflation | 0 |
| Mozambique | 28% | existing arrears, past crises, heavy debt service | 1 |
| Sao Tome and Principe | 25% | existing arrears, low reserves, weak growth | 0 |
| Republic of the Congo | 23% | existing arrears, past crises | 1 |
| Central African Republic | 22% | existing arrears, past crises | 1 |
| Gabon | 22% | existing arrears | 1 |
| Moldova | 21% | existing arrears, past crises, current account deficit | 0 |
| Tanzania | 20% | existing arrears, past crises | 1 |
| Sierra Leone | 17% | existing arrears | 1 |
| North Macedonia | 15% | existing arrears, past crises | 0 |
| Liberia | 14% | low reserves, existing arrears, high inflation | 0 |
| Ecuador | 12% | low reserves, weak growth, past crises | 0 |
| Dominica | 12% | current account deficit, low reserves | 0 |
| Nicaragua | 11% | existing arrears | 0 |
| Serbia | 10% | existing arrears, past crises | 0 |
| Belarus | 9% | existing arrears | 0 |
| Grenada | 9% | existing arrears, current account deficit, past crises | 0 |
| Gambia | 8% | existing arrears, high inflation | 1 |

![](5_crisis_scores.png)

Already in distress, so not scored (15): Afghanistan, DR Congo, Djibouti, Ethiopia, Ghana, Haiti, Iran, Lebanon, Myanmar, Sri Lanka, Suriname, Syria, Ukraine, Zambia, Zimbabwe.

## Test on 2013-2022

The model was chosen using 2000-2010 only. Each year is scored by a model trained only on outcomes known by then.

Ranking score: chance that a country heading into crisis is ranked above one that is not (0.5 = coin toss). Caught and right-when-flagged use the riskiest fifth each year.

| method | ranking score | no recent history | caught | right when flagged | rate overall | average score |
|---|---|---|---|---|---|---|
| Model | 0.77 | 0.73 | 0.62 | 0.23 | 0.07 | 0.09 |
| First version | 0.75 | 0.65 | 0.58 | 0.21 | 0.07 | 0.11 |
| Past crises and arrears only | 0.77 | 0.77 | 0.55 | 0.20 | 0.07 | 0.14 |
| Government debt / GDP only | 0.53 | 0.50 | 0.38 | 0.14 | 0.07 | 0.17 |

![](6_crisis_backtest.png)

## Are the percentages right?

| score | predicted | happened | cases |
|---|---|---|---|
| under 5% | 0.03 | 0.04 | 457 |
| 5-10% | 0.07 | 0.02 | 204 |
| 10-20% | 0.14 | 0.12 | 133 |
| 20-40% | 0.27 | 0.18 | 79 |
| over 40% | 0.52 | 0.63 | 19 |

## Known cases, scored just before

| country | scored at end of | score | rank |
|---|---|---|---|
| Argentina | 2019 | 42% | 2 of 93 |
| Ecuador | 2019 | 14% | 16 of 93 |
| Lebanon | 2019 | 4% | 47 of 93 |
| Suriname | 2019 | 4% | 43 of 93 |
| Ghana | 2021 | 5% | 45 of 90 |
| Sri Lanka | 2021 | 31% | 3 of 90 |
| Ukraine | 2021 | 54% | 1 of 90 |
| Ethiopia | 2021 | 30% | 4 of 90 |

## Warning signs (logistic half of the model)

| warning sign | effect of a one-SD increase (log-odds) |
|---|---|
| Reserves / external debt | -0.85 |
| Existing arrears | 0.57 |
| Crisis years in the past 15 | 0.36 |
| Inflation | 0.32 |
| Growth, 3-year average | -0.22 |
| Current account / GDP | -0.15 |
| Rise in government debt, 3 years | -0.13 |
| Debt service / exports | 0.11 |
| External public debt / GDP | -0.09 |
| Total government debt / GDP | 0.04 |
| Budget balance / GDP | -0.03 |
| Short-term share of external debt | -0.03 |
| Rise in arrears, 3 years | 0.01 |
