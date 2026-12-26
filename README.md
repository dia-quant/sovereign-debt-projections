# Sovereign debt projections and crisis risk

Projects general government debt (% of GDP) to 2031 for Ghana, Sri Lanka, Italy, Brazil and India,
breaks down past changes, stress-tests the outlook and gives tested 80% ranges.
A second model scores 93 developing countries on the chance of external debt distress within three years.
Results: [projections](output/results.md) and [crisis model](output/crisis.md).

## Run it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python scripts/fetch.py      # download sources, build data/panel.csv (add --refresh to re-download)
    .venv/bin/python scripts/report.py     # charts, tables, output/results.md
    .venv/bin/python scripts/crisis_report.py   # crisis model backtest, scores, output/crisis.md
    .venv/bin/python -m pytest -q

## Where things are

- `debtmodel/scenarios.py`: baseline assumptions. Change these first.
- `debtmodel/model.py`: debt equation, decomposition, stress tests.
- `debtmodel/ranges.py`: past IMF forecast errors and the 80% ranges built from them.
- `debtmodel/backtest.py`: checks the ranges on countries and years they were not built from.
- `debtmodel/data.py`: sources and derived ratios.
- `debtmodel/crisis_data.py`: what counts as a crisis, and the warning signs.
- `debtmodel/crisis.py`: the crisis model and its backtest.

## Method

`debt[t] = debt[t-1] * (1+i)(1 + a*e) / ((1+g)(1+p)) - primary balance + other`

`i` effective interest rate, `a` foreign-currency share, `e` depreciation, `g` real growth, `p` GDP deflator inflation.

- **Baseline.** Growth, primary balance and interest come from the IMF's October 2026 forecasts; inflation and exchange
  rates come from the Global Macro Database (release 2026_09), which mostly uses earlier IMF forecasts. For Sri Lanka, which has
  none there, we use the IMF's consumer price forecast and the exchange rate implied by its forecast of GDP in dollars.
  We assume no "other" debt-creating flows, which is the main reason our path can differ from the IMF's.
- **Stress tests**, from 2027: growth or primary balance one standard deviation (15 years) worse for two years;
  +200bp on new borrowing with 20% of debt repricing a year; a one-off 30% rise in the price of foreign currency;
  all four at half size.
- **80% ranges** (prediction intervals) come from how wrong the IMF's own debt forecasts were in nine archived editions,
  2010-2019, for over 180 countries. Errors are scaled by each country's debt level and past volatility, then pooled by
  years ahead. The range is placed around the IMF forecast, not our baseline, because that is what was tested.
  It leans upward because debt usually ended above the forecast (by a median of 10 points of GDP six years out).

## Crisis model

- **What counts as a crisis.** Unpaid interest and principal on external public debt jumps by at least 3% of that debt in a year,
  or at least 5% is rescheduled, after three years without either. The Global Macro Database's own crisis marker was not used:
  it misses Ghana and Sri Lanka in 2022 and Zambia in 2020.
- **Model.** Regularised logistic regression on 11 warning signs, for countries not already in distress. Gradient-boosted trees
  scored about the same, so the simpler model is used.
- **Backtest.** Each year from 2000 to 2022 is scored by a model trained only on outcomes known by then.

Its limits:

- **Most ranking power comes from history.** Past crises and existing arrears alone rank countries about as well (and slightly
  better from 2010 on). The economic signs help more with countries that have no recent history, but that rests on 13 countries.
- **It misses first-time crises and false alarms are common.** Flagging the riskiest fifth caught 60% of cases; about 3 in 10 flags were right.
  Lebanon ranked 54th of 93 at the end of 2019, just before it defaulted.
- **Scores run high.** Cases scored over 40% ended in distress 44% of the time, against 56% predicted.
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
- **Two forecast vintages are mixed** (see Baseline). 2025 figures are still partly estimates.
- **Foreign-currency share is a proxy**: external public debt over total debt. Zero for Italy. For Brazil and India it
  can include local-currency bonds held abroad.
- **Exchange rates are yearly averages**, while debt is valued at year-end. The gap lands in "other".
- **Debt ratios alone do not measure default risk.** See the crisis model.

## Sources

- Müller, Xu, Lehbib and Chen (2025), *The Global Macro Database*, NBER WP 33714, release 2026_09. Check its terms before redistributing data.
- IMF DataMapper: Fiscal Monitor (debt, overall and primary balance); World Economic Outlook, October 2026 (growth, prices, GDP in dollars).
- IMF World Economic Outlook archived databases, 2010-2019 (past forecasts).
- World Bank World Development Indicators and International Debt Statistics (external debt, arrears, rescheduling, reserves).
