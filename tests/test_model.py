import numpy as np, pandas as pd, pytest
from debtmodel import backtest, ranges, model as m
from debtmodel.data import load, COUNTRIES
from debtmodel.scenarios import baseline


@pytest.fixture(scope="module")
def panel(): return load()

def path(n=5, **kw):
    base = dict(eff_rate=.05, growth=.02, deflator=.03, depreciation=0., pb=0.)
    return pd.DataFrame({**base, **kw}, index=range(2026, 2026 + n))

def test_hand_calculation():
    # 100 * 1.10 / (1.00*1.05) - 2 = 102.7619
    assert m.step(100, .10, 0, 0, 0, .05, 2) == pytest.approx(102.761905)
    # half in FX, 20% depreciation: valuation gain on debt of 10%
    assert m.step(100, 0, .5, .2, 0, 0, 0) == pytest.approx(110)

def test_debt_stabilising_primary_balance():
    n = 1.02 * 1.03
    assert m.project(80, path(20, pb=80 * (1.05 / n - 1)), 0).iloc[-1] == pytest.approx(80)

@pytest.mark.parametrize("iso", COUNTRIES)
def test_decomposition_adds_up(panel, iso):
    x = m.decompose(m.history(panel, iso, 2025))
    assert len(x) >= 13
    assert np.allclose(x.drop(columns="change").sum(axis=1), x.change)

@pytest.mark.parametrize("iso", COUNTRIES)
def test_history_does_not_see_the_future(panel, iso):
    cols = ["pb", "sfa", "eff_rate"]
    pd.testing.assert_frame_equal(m.history(panel, iso, 2015)[cols], m.history(panel, iso, 2025).loc[:2015, cols])

@pytest.mark.parametrize("iso", COUNTRIES)
def test_primary_balance_less_interest_is_overall_balance(panel, iso):
    x = panel[(panel.iso == iso) & (panel.year >= 2002)].copy()
    prev = x.debt.shift(1)
    interest = prev * x.eff_rate / ((1 + x.growth) * (1 + x.deflator))
    assert np.allclose((x.pb - interest - x.balance).iloc[1:], 0, atol=1e-5)

@pytest.mark.parametrize("iso", COUNTRIES)
def test_every_stress_raises_debt(panel, iso):
    h, d0, p, a = baseline(panel, iso)
    base = m.project(d0, p, a).iloc[-1]
    for name, q in m.stress_paths(p, h, 2027).items():
        end = m.project(d0, q, a).iloc[-1]
        assert end == pytest.approx(base) if (name == "Currency" and a == 0) else end > base, name


@pytest.fixture(scope="module")
def errors(): return ranges.load()

def test_errors_match_a_published_forecast(errors):
    # WEO October 2019, Sri Lanka: error is actual change less forecast change
    x = errors[(errors.iso == "LKA") & (errors.edition == 2019)].set_index("k")
    p = load(); a = p[p.iso == "LKA"].set_index("year").debt
    assert x.error[4] == pytest.approx((a[2022] - a[2018]) - (x.forecast[4] - x.debt0[4]), abs=.1)

def test_later_years_backtest_uses_no_future_errors(errors):
    changed = errors.copy(); changed.loc[changed.year >= 2016, "error"] = 999
    cols = ["p10", "p50", "p90"]
    a, b = (backtest.later_years(x) for x in (errors, changed))
    assert np.allclose(a[a.edition <= 2016][cols], b[b.edition <= 2016][cols])

def test_ranges_cover_what_they_claim(errors):
    assert backtest.coverage(backtest.new_countries(errors)) == pytest.approx(.80, abs=.02)
    assert backtest.coverage(backtest.later_years(errors)) > .70

def test_range_widens_with_volatility_and_debt(errors):
    w = lambda d, v: (lambda q: q[.9] - q[.1])(ranges.quantiles(errors, d, v))
    assert (w(100, 5) > w(100, 2)).all() and (w(100, 5) > w(40, 5)).all()

def test_drawn_misses_match_the_range(errors):
    m = ranges.sample_misses(errors); q = ranges.quantiles(errors, 1.0, 1.0) / ranges.scale(1.0, 1.0)
    assert len(m) == 150 and not m.index.duplicated().any()
    assert (m[6] > q[.9][6]).mean() == pytest.approx(.1, abs=.02) and (m[6] < q[.1][6]).mean() == pytest.approx(.1, abs=.02)
    assert (m[3] > q[.9][3]).mean() == pytest.approx(.1, abs=.05)

def test_baseline_is_close_enough_to_the_imf_to_show(panel):
    """The rule for adding a country: complete forecasts, and a baseline within 10 points of the IMF's debt in 2031."""
    from debtmodel.data import COUNTRIES
    from debtmodel.model import project
    from debtmodel.scenarios import baseline
    for iso in COUNTRIES:
        _, d0, p, a = baseline(panel, iso)
        imf = panel[(panel.iso == iso) & (panel.year == 2031)].debt.item()
        assert abs(project(d0, p, a).iloc[-1] - imf) < 10, iso
        assert p.depreciation.diff().abs().max() < .15, iso     # no joins between forecast vintages

def test_landing_page_evidence_is_current(panel):
    import json
    from debtmodel.data import COUNTRIES, ROOT
    from debtmodel.model import project
    from debtmodel.scenarios import baseline
    gaps = json.loads((ROOT / "data" / "decisions.json").read_text())["gaps"]
    for iso in COUNTRIES:
        _, d0, p, a = baseline(panel, iso)
        imf = panel[(panel.iso == iso) & (panel.year == 2031)].debt.item()
        assert project(d0, p, a).iloc[-1] - imf == pytest.approx(gaps[iso], abs=.06), iso
    assert all(abs(v) > 10 for k, v in gaps.items() if k not in COUNTRIES)
