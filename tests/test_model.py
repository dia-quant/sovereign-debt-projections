import numpy as np, pandas as pd, pytest
from debtmodel import model as m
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

def test_zero_shocks_collapse_to_baseline():
    pool = pd.DataFrame(0., index=range(10), columns=m.SHOCKS)
    s = m.simulate(80, path(), .3, pool, n=50)
    assert np.allclose(s, m.project(80, path(), .3).to_numpy())

@pytest.mark.parametrize("iso", COUNTRIES)
def test_every_stress_raises_debt(panel, iso):
    h, d0, p, a = baseline(panel, iso)
    base = m.project(d0, p, a).iloc[-1]
    for name, q in m.stress_paths(p, h, 2027).items():
        end = m.project(d0, q, a).iloc[-1]
        assert end == pytest.approx(base) if (name == "Currency" and a == 0) else end > base, name

def test_simulated_shocks_are_unbiased():
    # pb enters linearly, so with no interest-growth gap the mean path must equal the baseline
    pool = pd.DataFrame(0., index=range(15), columns=m.SHOCKS)
    pool["pb"] = np.r_[np.full(5, -1.), np.full(5, 3.), np.full(5, -2.)]
    p = path(eff_rate=0., growth=0., deflator=0.)
    s = m.simulate(80, p, 0, pool, n=40000)
    assert s.mean(axis=0) == pytest.approx(np.full(5, 80.), abs=.2)
