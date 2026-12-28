# Sovereign debt projections and crisis risk

**[Why we picked what we picked](https://dia-quant.github.io/sovereign-debt-projections/)** and **[the interactive explorer](https://dia-quant.github.io/sovereign-debt-projections/dashboard.html)**

Projects general government debt (% of GDP) to 2031 for ten countries (Ghana, Sri Lanka, Italy,
Brazil, India, Kenya, Egypt, Nigeria, Tunisia and Turkey), breaks down past changes, stress-tests the outlook and gives tested 80% ranges.
A second model scores 93 developing countries on the chance of external debt distress within three years.
Results: [projections](output/results.md) and [crisis model](output/crisis.md).

## Run it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python scripts/fetch.py      # download sources, build data/panel.csv (add --refresh to re-download)
    .venv/bin/python scripts/report.py     # charts, tables, output/results.md
    .venv/bin/python scripts/crisis_report.py   # crisis model backtest, scores, output/crisis.md
    .venv/bin/python scripts/dashboard.py       # web pages: output/index.html and output/dashboard.html
    .venv/bin/python -m pytest -q

## Where things are

- `debtmodel/scenarios.py`: baseline assumptions. Change these first.
- `debtmodel/model.py`: debt equation, decomposition, stress tests.
- `debtmodel/ranges.py`: past IMF forecast errors and the 80% ranges built from them.
- `debtmodel/backtest.py`: checks the ranges on countries and years they were not built from.
- `debtmodel/data.py`: sources and derived ratios.
- `debtmodel/crisis_data.py`: what counts as a crisis, and the warning signs.
- `debtmodel/crisis.py`: the crisis model and its backtest.
- `dashboard/map.json`: the dotted world map, made by `scripts/map.cjs` from Natural Earth. It only needs rebuilding if the map changes.
- `dashboard/template.html`: the interactive page. Its JavaScript repeats the debt equation in `model.py`, so change both together. The live site is served from the
  `gh-pages` branch, where `output/index.html` and `output/dashboard.html` are copied; it does not update by itself.
- `dashboard/landing.html`: the landing page, which explains the choices. Its evidence comes from the results and from
  `data/decisions.json` (made by `scripts/decisions.py`). Update its wording when a choice changes.

## Method

`debt[t] = debt[t-1] * (1+i)(1 + a*e) / ((1+g)(1+p)) - primary balance + other`

`i` effective interest rate, `a` foreign-currency share, `e` depreciation, `g` real growth, `p` GDP deflator inflation.

- **Baseline.** Growth, primary balance and interest come from the IMF's October 2026 forecasts. Inflation (the GDP deflator) and
  exchange rates are worked out from the IMF's own GDP figures: GDP in national currency is GDP at purchasing power parity times
  the implied conversion rate, compared with real growth for prices and with GDP in dollars for the exchange rate.
  We assume no "other" debt-creating flows, which is the main reason our path can differ from the IMF's.
- **Stress tests**, from 2027: growth or primary balance one standard deviation (15 years) worse for two years;
  +200bp on new borrowing with 20% of debt repricing a year; a one-off 30% rise in the price of foreign currency;
  all four at half size.
- **80% ranges** (prediction intervals) come from how wrong the IMF's own debt forecasts were in nine archived editions,
  2010-2019, for over 180 countries. Errors are scaled by each country's debt level and past volatility, then pooled by
  years ahead. The range is placed around the IMF forecast, not our baseline, because that is what was tested.
  It leans upward because debt usually ended above the forecast (by a median of 10 points of GDP six years out).

### Which countries are included

A country needs complete IMF forecasts and a baseline within 10 points of the IMF's own 2031 debt forecast (a test checks this).
Left out so far:

- **Argentina and Mozambique**: our baselines end 24 and 17 points below the IMF's, so they would look falsely reassuring.
- **Bolivia and Pakistan**: the IMF publishes no GDP in dollars after 2026, so there is no exchange-rate path.
- **Senegal and Ecuador**: no IMF debt forecasts.
- **South Africa, Mexico, Colombia, Indonesia**: the data is complete, but foreign holdings of local-currency bonds probably inflate the
  foreign-currency share.

## Crisis model

- **What counts as a crisis.** Unpaid interest and principal on external public debt jumps by at least 3% of that debt in a year,
  or at least 5% is rescheduled, after three years without either. A ready-made list of crisis dates was not used:
  it misses Ghana and Sri Lanka in 2022 and Zambia in 2020.
- **Model.** The average of a regularised logistic regression and gradient-boosted trees, on 13 warning signs, for countries not
  already in distress. Recent years count more (weight halves every 10 years), because crises were far more common in the 1980s and 1990s.
- **How it was chosen.** 21 set-ups were compared on 2000-2010 only (the main ones are in `scripts/crisis_select.py`), and the winner was then tested on 2013-2022.
  After the data moved to IMF and World Bank sources the comparison was rerun, and the choice was kept: its log loss on 2000-2010 is 0.326,
  against 0.324 for the best option listed in the script.
  US interest rates, creditor mix, reserve losses, currency falls and debt falling due were tried and did not help.
- **Result on 2013-2022.** Ranking score 0.77 (first version 0.75); log loss about 7% lower; average score 9% against 7% that happened (first version 11%).

Its limits:

- **Most ranking power comes from history.** Past crises and existing arrears alone also score 0.77, and do slightly better for countries with
  little history (which rests on only 9 countries). The full model mainly gives more realistic percentages and catches more cases.
- **It misses first-time crises and false alarms are common.** Flagging the riskiest fifth caught 62% of cases; about 1 in 4 flags were right.
  Lebanon (end of 2019) and Ghana (end of 2021) ranked mid-table just before defaulting.
- **Middling scores still run high.** Scores of 5-10% and 20-40% came true less often than stated.
- **Some fitted weights are counterintuitive** (external debt/GDP and rising government debt slightly lower the logistic score), a sign
  of overlapping signs and few crises. They are left out of the listed reasons.
- **The label is about foreign creditors.** It caught 18 of 26 well-known defaults we listed. It misses bond swaps without missed
  payments and domestic-debt defaults, and it includes some small or technical events. Old unresolved arrears raise some scores.
- **Developing countries only.** The World Bank debt data excludes Italy and other advanced economies.
- **Hindsight in the data.** The backtest uses today's revised figures, and arrears are published about a year late.
  Missing signs (often 2025 reserves) are filled with the typical value.

## Known weaknesses of the projections

- **Crisis countries escape the range more often.** Overall it held 80% of outcomes for unseen countries and 75% for later
  years, but for Sri Lanka and Ghana it held fewer than half in the later-years test. Read their ranges as too narrow.
- **It assumes the IMF is as optimistic now as in 2010-2019.** All those editions' longer forecasts run into COVID, though the
  bias was similar before 2020. If forecasts have improved, the ranges sit too high.
- **Fewer independent tests than it looks.** The scaling was chosen from four options using these same tests. Overlapping years and global shocks mean thousands of errors, but only a few episodes.
- **"Actual" debt is today's revised figure.** Editions for 2014 and from 2020 on could not be downloaded.
- **Interest is net** of what the government earns on its assets, following the IMF's primary balance. This matters most for
  Brazil, whose gross interest bill is noticeably larger.
- **2025 figures are still partly estimates.**
- **Foreign-currency share is a proxy**: external public debt over total debt. Zero for Italy. For Brazil, India, Turkey and Egypt it
  can include local-currency bonds held abroad.
- **Exchange rates are yearly averages**, while debt is valued at year-end. The gap lands in "other".
- **Debt ratios alone do not measure default risk.** See the crisis model.

## Sources

- IMF DataMapper: Fiscal Monitor (debt, overall and primary balance); World Economic Outlook, October 2026 (growth, consumer prices, GDP in dollars and at
  purchasing power parity, current account, debt); Historical Public Debt, Global Debt and Public Finances in Modern History (older debt and budgets).
- IMF World Economic Outlook archived databases, 2010-2019 (past forecasts).
- World Bank World Development Indicators and International Debt Statistics (external debt, arrears, rescheduling, reserves, exports, GDP).
  Licensed CC BY 4.0.

Projections, ranges and scores are calculated from these sources; neither institution endorses them.

## License

The code is under the [MIT license](LICENSE). The data is not: files in `data/`, and figures built from them, remain under the
terms of the [IMF](https://www.imf.org/en/about/copyright-and-terms) and the
[World Bank](https://datacatalog.worldbank.org/search/dataset/0038015/international-debt-statistics) (CC BY 4.0). Credit them if you reuse it.
