# Sovereign debt projections

Projects general government debt (% of GDP) to 2031 for Ghana, Sri Lanka, Italy, Brazil and India,
breaks down past changes, stress-tests the outlook and backtests the method.
Results: [output/results.md](output/results.md).

## Run it

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python scripts/fetch.py      # download sources, build data/panel.csv (add --refresh to re-download)
    .venv/bin/python scripts/report.py     # charts, tables, output/results.md
    .venv/bin/python -m pytest -q

## Where things are

- `debtmodel/scenarios.py`: baseline assumptions. Change these first.
- `debtmodel/model.py`: debt equation, decomposition, stress tests, simulation.
- `debtmodel/backtest.py`: the pretend-it-is-year-T test.
- `debtmodel/data.py`: sources and derived ratios.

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
- **Simulation.** Resamples each country's last 15 years of joint shocks, plus one persistent deviation per path.

## Known weaknesses

- **The 80% range is too narrow.** In the backtest it contained the outcome roughly two-thirds of the time.
- **Trailing averages do not forecast well.** In the backtest they did slightly worse than assuming unchanged debt.
  The live baseline uses published forecasts instead, which this backtest does not evaluate.
- **The backtest is generous.** It uses today's revised data, not what was known then. Its windows overlap and
  most include COVID, so there are far fewer independent observations than the row count suggests.
- **Interest is net** of what the government earns on its assets, following the IMF's primary balance. This matters most for
  Brazil, whose gross interest bill is noticeably larger.
- **Two forecast vintages are mixed** (see Baseline). 2025 figures are still partly estimates.
- **Foreign-currency share is a proxy**: external public debt over total debt. Zero for Italy. For Brazil and India it
  can include local-currency bonds held abroad.
- **Exchange rates are yearly averages**, while debt is valued at year-end. The gap lands in "other".
- **Debt ratios alone do not measure default risk.** Liquidity, reserves and maturities are not modelled yet.

## Sources

- Müller, Xu, Lehbib and Chen (2025), *The Global Macro Database*, NBER WP 33714, release 2026_09. Check its terms before redistributing data.
- IMF DataMapper: Fiscal Monitor (debt, overall and primary balance); World Economic Outlook, October 2026 (growth, prices, GDP in dollars).
- World Bank: `DT.DOD.DPPG.CD` (public external debt).
