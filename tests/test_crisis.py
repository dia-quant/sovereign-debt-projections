import numpy as np, pandas as pd, pytest
from debtmodel import crisis as c
from debtmodel.crisis_data import label, PANEL


@pytest.fixture(scope="module")
def panel(): return pd.read_csv(PANEL)

def test_label_starts_once_per_spell():
    yrs = range(2010, 2022)
    a = pd.DataFrame({"X": [0, 0, 5, 9, 9, 9, 9, 9, 9, 13, 13, 13.]}, index=yrs)
    event, start, inside = label(a, a * 0)
    assert list(event.index[event.X]) == [2012, 2013, 2019]
    assert list(start.index[start.X]) == [2012, 2019]                 # 2013 belongs to the 2012 spell
    assert inside.X[2015] and not inside.X[2016]

@pytest.mark.parametrize("iso,year", [("LKA", 2022), ("GHA", 2022), ("LBN", 2020), ("ARG", 2020), ("ECU", 2020), ("SUR", 2020)])
def test_known_defaults_are_labelled(panel, iso, year):
    assert panel[(panel.iso == iso) & (panel.year == year)].start.item()

@pytest.mark.parametrize("iso", ["IND", "BRA", "TUR"])
def test_no_false_labels(panel, iso):
    assert not panel[(panel.iso == iso) & (panel.year >= 2010)].event.any()

def test_target_looks_exactly_three_years_ahead(panel):
    r = c.sample(panel, 2025).set_index(["iso", "year"]).y
    assert [r["LKA", y] for y in (2018, 2019, 2020, 2021)] == [0, 1, 1, 1]
    assert np.isnan(r["IND", 2023]) and ("LKA", 2022) not in r.index

def test_backtest_ignores_later_outcomes(panel):
    r = c.sample(panel, 2025); changed = r.copy()
    late = changed.year > 2010 - c.AHEAD
    changed.loc[late & changed.y.notna(), "y"] = 1 - changed.y
    a, b = (c.backtest(x, years=[2010]).p for x in (r, changed))
    assert np.allclose(a, b)

def test_recent_years_weigh_more():
    w = c.weights(pd.Series([2000, 2010]), 10)
    assert w[1] == pytest.approx(2 * w[0]) and w.mean() == pytest.approx(1)

def test_held_out_performance_does_not_regress(panel):
    from sklearn.metrics import roc_auc_score
    b = c.backtest(c.sample(panel, 2025), years=range(2013, 2023))
    assert roc_auc_score(b.y, b.p) > .75

def test_reasons_point_the_right_way(panel):
    rows = c.sample(panel, 2025); s, _ = c.score_now(rows, 2025); now = rows[rows.year == 2025].set_index("iso")
    for sign, (text, way) in c.REASONS.items():
        named = s.iso[s.drivers.str.split(", ").apply(lambda d: text in d)]
        if len(named):
            assert ((now[sign][named] - now[sign].median()) * way > 0).mean() > .8, sign

def test_only_countries_with_readable_names(panel):
    assert not panel.iso.isin(["SSA", "SSF", "LMY", "EAP"]).any() and panel.country.notna().all()
    assert not panel.country.str.contains(",").any()

def test_older_debt_series_join_without_a_jump():
    from debtmodel.crisis_data import fill
    new = pd.DataFrame({"A": [np.nan, np.nan, 50., 52]}, index=range(2000, 2004)); old = pd.DataFrame({"A": [36., 38, 40, 99]}, index=new.index)
    assert fill([new, old], link=True).A.tolist() == pytest.approx([45, 47.5, 50, 52])
    assert fill([new, old]).A.tolist() == [36, 38, 50, 52]
