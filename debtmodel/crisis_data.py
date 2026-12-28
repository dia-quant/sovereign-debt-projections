"""Country-year panel for the crisis model: crisis starts and warning signs (data/crisis_panel.csv)."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .data import RAW, ROOT, LAST_ACTUAL, _get, fetch, imf_table, wb_table

PANEL = ROOT / "data" / "crisis_panel.csv"
API = "https://api.worldbank.org/v2"
WDI = {"reserves": "FI.RES.TOTL.CD", "ext_debt": "DT.DOD.DECT.CD", "short_term": "DT.DOD.DSTC.CD",
       "service": "DT.TDS.DECT.CD", "ppg": "DT.DOD.DPPG.CD"}
# Economy-wide series, in order of preference; later ones only fill gaps. (source, code)
MACRO = {"gdp": [("wb", "NY.GDP.MKTP.CD"), ("imf", "NGDPD")], "growth": [("imf", "NGDP_RPCH"), ("wb", "NY.GDP.MKTP.KD.ZG")],
         "inflation": [("imf", "PCPIPCH"), ("wb", "FP.CPI.TOTL.ZG")], "current_account": [("imf", "BCA_NGDPD"), ("wb", "BN.CAB.XOKA.GD.ZS")],
         "exports": [("wb", "BX.GSR.GNFS.CD"), ("wb", "NE.EXP.GNFS.CD")], "fx": [("wb", "PA.NUS.FCRF")], "us_rate": [("wb", "FR.INR.LEND")],
         # WEO, Historical Public Debt, Global Debt (general), Public Finances in Modern History, Global Debt (central)
         "gov_debt": [("imf", c) for c in ("GGXWDG_NGDP", "DEBT1", "GG_DEBT_GDP", "d", "CG_DEBT_GDP")]}
BALANCE = ("GGXCNL_G01_GDP_PT", "rev", "exp")          # Fiscal Monitor; before that, revenue less expenditure
# International Debt Statistics (World Bank source 6) needs its own API path
IDS = {"int_arrears_official": "DT.IXA.OFFT.CD", "prin_arrears_official": "DT.AXA.OFFT.CD",
       "int_arrears_private": "DT.IXA.PRVT.CD", "prin_arrears_private": "DT.AXA.PRVT.CD", "rescheduled": "DT.TXR.DPPG.CD",
       "principal": "DT.AMT.DLXF.CD", "interest": "DT.INT.DPPG.CD", "private": "DT.DOD.PRVT.CD", "variable": "DT.DOD.VTOT.CD"}

NAMES = {"IRN": "Iran", "VNM": "Vietnam", "SOM": "Somalia", "COD": "DR Congo", "COG": "Republic of the Congo", "GMB": "Gambia", "TUR": "Turkey",
         "LAO": "Laos", "KGZ": "Kyrgyzstan", "YEM": "Yemen", "SYR": "Syria", "EGY": "Egypt", "CIV": "Ivory Coast"}

ARREARS_JUMP, RESCHEDULED, CLEAR_YEARS = 3.0, 5.0, 3   # % of public external debt; years


def download(refresh=False):
    codes = lambda src: [c for v in MACRO.values() for k, c in v if k == src]
    fetch([*codes("imf"), *BALANCE], [*WDI.values(), *codes("wb")], refresh)
    jobs = [(f"{API}/sources/6/country/all/series/{c}/counterpart-area/WLD/time/all?format=json&per_page=15000", RAW / "ids" / f"{c}.json") for c in IDS.values()]
    jobs.append((f"{API}/country?format=json&per_page=400", RAW / "countries.json"))
    (RAW / "ids").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: _get(*j), [j for j in jobs if refresh or not j[1].exists()]))


def _wdi(code):
    return wb_table(code).unstack().dropna()             # (country, year)


def fill(tables, link=False):
    """First table, with gaps filled from the next ones. link: scale earlier years so the join has no jump."""
    out = tables[0].copy()
    for t in tables[1:]:
        t = t.reindex(index=out.index, columns=out.columns)
        if link:
            start = out.apply(pd.Series.first_valid_index)
            for c, y in start.dropna().items():
                k = out.at[y, c] / t.at[y, c] if t.at[y, c] else np.nan
                if 1 / 3 < k < 3:
                    t.loc[t.index < y, c] *= k
        out = out.fillna(t)
    return out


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
    # Countries only: the World Bank lists regional totals alongside them, with no region of their own
    names = {x["id"]: x["name"] for x in json.loads((RAW / "countries.json").read_text())[1] if x["region"]["id"] != "NA"}
    names.update({k: v for k, v in NAMES.items() if k in names})
    raw = pd.DataFrame({**{k: _wdi(c) for k, c in WDI.items()}, **{k: _ids(c) for k, c in IDS.items()}})
    raw = raw[raw.index.get_level_values(0).isin(names) & (raw.ppg > 0)]
    isos = raw.index.get_level_values(0).unique()
    t = lambda s: s.unstack(0).reindex(index=range(1970, LAST_ACTUAL + 1), columns=isos)      # year x country
    grid = lambda src, c: (wb_table if src == "wb" else imf_table)(c).reindex(index=range(1970, LAST_ACTUAL + 1), columns=isos)
    macro = {k: fill([grid(*x) * (1e9 if x[1] == "NGDPD" else 1) for x in v], link=k == "gov_debt") for k, v in MACRO.items() if k != "us_rate"}
    ppg = t(raw.ppg)
    arrears = 100 * t(raw[[c for c in IDS if "arrears" in c]].sum(axis=1, min_count=4)) / ppg
    event, start, in_crisis = label(arrears, 100 * t(raw.rescheduled) / ppg, jump, resch)
    observed = arrears.notna() & arrears.shift(1).notna()
    gdp, exports, account = macro["gdp"], macro["exports"], macro["current_account"]
    f = {
        "ppg_gdp": 100 * ppg / gdp,
        "gov_debt": macro["gov_debt"],
        "reserves_debt": 100 * t(raw.reserves) / t(raw.ext_debt),
        "service_exports": 100 * t(raw.service) / exports,
        "short_share": 100 * t(raw.short_term) / t(raw.ext_debt),
        "current_account": account,
        "gov_balance": fill([grid("imf", BALANCE[0]), grid("imf", BALANCE[1]) - grid("imf", BALANCE[2])]),
        "growth3": macro["growth"].rolling(3, min_periods=2).mean(),
        "inflation": macro["inflation"],
        "arrears": arrears,
        "past_crisis_years": event.astype(int).rolling(15, min_periods=1).sum(),
    }
    # Candidate signs added later; scripts/crisis_select.py decides which are used
    ext, res = t(raw.ext_debt), t(raw.reserves)
    us = wb_table(MACRO["us_rate"][0][1])["USA"].reindex(range(1970, LAST_ACTUAL + 1))
    f.update({
        "need_reserves": 100 * (t(raw.short_term) + t(raw.principal) - account / 100 * gdp) / res,
        "reserves_change": 100 * res.diff(2) / ext.shift(2),
        "private_share": 100 * t(raw.private) / ppg,
        "variable_share": 100 * t(raw.variable) / ext,
        "interest_exports": 100 * t(raw.interest) / exports,
        "debt_change3": macro["gov_debt"].diff(3),
        "depreciation": 100 * macro["fx"].pct_change(fill_method=None),
        "arrears_change3": arrears.diff(3),
        "us_rate": pd.DataFrame({i: us for i in isos}),
        "us_rate_change": pd.DataFrame({i: us.diff(2) for i in isos}),
    })
    f.update(event=event, start=start, in_crisis=in_crisis, observed=observed)
    p = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1).rename_axis(["year", "iso"]).reset_index()
    p.insert(1, "country", p.iso.map(names))
    return p[p.observed].drop(columns="observed").replace([np.inf, -np.inf], np.nan).sort_values(["iso", "year"]).reset_index(drop=True)
