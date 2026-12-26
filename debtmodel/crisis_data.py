"""Country-year panel for the crisis model: crisis starts and warning signs (data/crisis_panel.csv)."""
import json, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .data import RAW, ROOT, GMD_VERSION, LAST_ACTUAL, _get

PANEL = ROOT / "data" / "crisis_panel.csv"
API = "https://api.worldbank.org/v2"
WDI = {"reserves": "FI.RES.TOTL.CD", "ext_debt": "DT.DOD.DECT.CD", "short_term": "DT.DOD.DSTC.CD",
       "service": "DT.TDS.DECT.CD", "ppg": "DT.DOD.DPPG.CD"}
# International Debt Statistics (World Bank source 6) needs its own API path
IDS = {"int_arrears_official": "DT.IXA.OFFT.CD", "prin_arrears_official": "DT.AXA.OFFT.CD",
       "int_arrears_private": "DT.IXA.PRVT.CD", "prin_arrears_private": "DT.AXA.PRVT.CD", "rescheduled": "DT.TXR.DPPG.CD",
       "principal": "DT.AMT.DLXF.CD", "interest": "DT.INT.DPPG.CD", "private": "DT.DOD.PRVT.CD", "variable": "DT.DOD.VTOT.CD"}

ARREARS_JUMP, RESCHEDULED, CLEAR_YEARS = 3.0, 5.0, 3   # % of public external debt; years


def download(refresh=False):
    jobs = [(f"{API}/country/all/indicator/{c}?format=json&date=1970:2025&per_page=20000", RAW / "wb_all" / f"{c}.json") for c in WDI.values()]
    jobs += [(f"{API}/sources/6/country/all/series/{c}/counterpart-area/WLD/time/all?format=json&per_page=15000", RAW / "ids" / f"{c}.json") for c in IDS.values()]
    for d in ("wb_all", "ids"):
        (RAW / d).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: _get(*j), [j for j in jobs if refresh or not j[1].exists()]))


def _wdi(code):
    rows = json.loads((RAW / "wb_all" / f"{code}.json").read_text())[1]
    return pd.Series({(r["countryiso3code"], int(r["date"])): r["value"] for r in rows if r["countryiso3code"]}, dtype=float)


def _ids(code):
    page = json.loads((RAW / "ids" / f"{code}.json").read_text())
    if page["pages"] != 1:
        raise ValueError(f"{code}: more than one page of results")
    out = {}
    for r in page["source"]["data"]:
        v = {x["concept"]: x["id"] for x in r["variable"]}
        out[v["Country"], int(v["Time"][2:])] = r["value"]
    return pd.Series(out, dtype=float)


def label(arrears, rescheduled, jump=ARREARS_JUMP, resch=RESCHEDULED, clear=CLEAR_YEARS):
    """arrears, rescheduled: year x country tables, % of public external debt. Returns (event, start, in_crisis)."""
    event = (arrears.diff() >= jump) | (rescheduled >= resch)
    recent = event.shift(1, fill_value=False).astype(int).rolling(clear, min_periods=1).max().astype(bool)
    return event, event & ~recent, event.astype(int).rolling(clear, min_periods=1).max().astype(bool)


def build(jump=ARREARS_JUMP, resch=RESCHEDULED):
    g = pd.read_stata(RAW / f"GMD_{GMD_VERSION}.dta", convert_categoricals=False)
    g = g[g.year.between(1965, LAST_ACTUAL)].assign(year=lambda x: x.year.astype(int)).set_index(["ISO3", "year"])
    names = g.countryname.groupby(level=0).first()
    raw = pd.DataFrame({**{k: _wdi(c) for k, c in WDI.items()}, **{k: _ids(c) for k, c in IDS.items()}})
    raw = raw[raw.index.get_level_values(0).isin(names.index) & (raw.ppg > 0)]
    isos = raw.index.get_level_values(0).unique()
    t = lambda s: s.unstack(0).reindex(index=range(1970, LAST_ACTUAL + 1), columns=isos)      # year x country
    m = lambda c: t(g[c])
    ppg = t(raw.ppg)
    arrears = 100 * t(raw[[c for c in IDS if "arrears" in c]].sum(axis=1, min_count=4)) / ppg
    event, start, in_crisis = label(arrears, 100 * t(raw.rescheduled) / ppg, jump, resch)
    observed = arrears.notna() & arrears.shift(1).notna()
    gdp, growth = m("nGDP_USD") * 1e6, 100 * m("rGDP").pct_change(fill_method=None)
    f = {
        "ppg_gdp": 100 * ppg / gdp,
        "gov_debt": m("govdebt_GDP"),
        "reserves_debt": 100 * t(raw.reserves) / t(raw.ext_debt),
        "service_exports": 100 * t(raw.service) / (m("exports_USD") * 1e6),
        "short_share": 100 * t(raw.short_term) / t(raw.ext_debt),
        "current_account": m("CA_GDP"),
        "gov_balance": m("govdef_GDP"),
        "growth3": growth.rolling(3, min_periods=2).mean(),
        "inflation": 100 * m("CPI").pct_change(fill_method=None),
        "arrears": arrears,
        "past_crisis_years": event.astype(int).rolling(15, min_periods=1).sum(),
    }
    # Candidate signs added later; scripts/crisis_select.py decides which are used
    ext, res, usa = t(raw.ext_debt), t(raw.reserves), g.loc["USA"].reindex(range(1970, LAST_ACTUAL + 1))
    f.update({
        "need_reserves": 100 * (t(raw.short_term) + t(raw.principal) - m("CA_USD") * 1e6) / res,
        "reserves_change": 100 * res.diff(2) / ext.shift(2),
        "private_share": 100 * t(raw.private) / ppg,
        "variable_share": 100 * t(raw.variable) / ext,
        "interest_exports": 100 * t(raw.interest) / (m("exports_USD") * 1e6),
        "debt_change3": m("govdebt_GDP").diff(3),
        "depreciation": 100 * m("USDfx").pct_change(fill_method=None),
        "arrears_change3": arrears.diff(3),
        "us_rate": pd.DataFrame({i: usa.strate for i in isos}),
        "us_rate_change": pd.DataFrame({i: usa.strate.diff(2) for i in isos}),
    })
    f.update(event=event, start=start, in_crisis=in_crisis, observed=observed)
    p = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1).rename_axis(["year", "iso"]).reset_index()
    p.insert(1, "country", p.iso.map(names))
    return p[p.observed].drop(columns="observed").replace([np.inf, -np.inf], np.nan).sort_values(["iso", "year"]).reset_index(drop=True)
