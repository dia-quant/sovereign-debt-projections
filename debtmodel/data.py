"""Download the sources and build one tidy country-year panel (data/panel.csv)."""
import json, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, PANEL = ROOT / "data" / "raw", ROOT / "data" / "panel.csv"
COUNTRIES = {"GHA": "Ghana", "LKA": "Sri Lanka", "ITA": "Italy", "BRA": "Brazil", "IND": "India",
             "KEN": "Kenya", "EGY": "Egypt", "NGA": "Nigeria", "TUN": "Tunisia", "TUR": "Turkey"}
WB = {"ext_public_usd": "DT.DOD.DPPG.CD"}
# IMF DataMapper codes: Fiscal Monitor (debt, balances) and World Economic Outlook (the rest)
IMF = {"debt": "G_XWDG_G01_GDP_PT", "balance": "GGXCNL_G01_GDP_PT", "pb": "GGXONLB_G01_GDP_PT", "growth": "NGDP_RPCH",
       "gdp_usd": "NGDPD", "gdp_ppp": "PPPGDP", "ppp_rate": "PPPEX"}
LAST_ACTUAL = 2025


def _get(url, path):
    # curl, because it honours the proxy/CA settings of whatever machine this runs on
    tmp = path.with_suffix(".part")
    subprocess.run(["curl", "-sSfL", "--retry", "2", "-m", "120", "-o", tmp, url], check=True)
    tmp.replace(path)


def fetch(imf=(), wb=(), refresh=False):
    """Download IMF DataMapper and World Bank indicator series that are not already here."""
    (RAW / "wb_all").mkdir(parents=True, exist_ok=True)
    jobs = [(f"https://api.worldbank.org/v2/country/all/indicator/{c}?format=json&date=1970:{LAST_ACTUAL}&per_page=20000",
             RAW / "wb_all" / f"{c}.json") for c in wb]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: _get(*j), [j for j in jobs if refresh or not j[1].exists()]))
    for c in imf:
        if refresh or not (RAW / f"{c}.json").exists():
            _get(f"https://www.imf.org/external/datamapper/api/v1/{c}", RAW / f"{c}.json")
            time.sleep(3)              # the site limits rapid requests


def download(refresh=False):
    fetch(IMF.values(), WB.values(), refresh)


def wb_table(code):
    """World Bank indicator as a year x country table."""
    page, rows = json.loads((RAW / "wb_all" / f"{code}.json").read_text())
    if page["pages"] != 1:
        raise ValueError(f"{code}: more than one page of results")
    s = pd.Series({(int(r["date"]), r["countryiso3code"]): r["value"] for r in rows if r["countryiso3code"]}, dtype=float)
    return s.unstack().sort_index()


def imf_table(code):
    """IMF DataMapper indicator as a year x country table."""
    values = json.loads((RAW / f"{code}.json").read_text())["values"][code]
    return pd.DataFrame({c: pd.Series({int(y): v for y, v in s.items()}, dtype=float) for c, s in values.items()}).sort_index()


def build_panel(countries=COUNTRIES):
    grid = pd.MultiIndex.from_product([list(countries), range(1999, 2032)], names=["iso", "year"])
    cols = {**{n: imf_table(c) for n, c in IMF.items()}, **{n: wb_table(c) for n, c in WB.items()}}
    p = pd.DataFrame({n: t.reindex(columns=list(countries)).unstack().reindex(grid) for n, t in cols.items()})
    return add_ratios(p.reset_index())


def add_ratios(p):
    """Rates are fractions; debt, balance and pb are % of GDP."""
    p["growth"] = p.growth / 100
    # GDP in national currency is GDP at purchasing power parity times the IMF's implied conversion rate. Against real
    # growth it gives GDP prices; against GDP in dollars, the exchange rate. History and forecasts share one vintage.
    p["ngdp"] = p.gdp_ppp * p.ppp_rate                     # billions of national currency
    p["fx"] = p.ngdp / p.gdp_usd                           # national currency per dollar, yearly average
    by = p.groupby("iso")
    p["deflator"] = (1 + by.ngdp.pct_change(fill_method=None)) / (1 + p.growth) - 1
    p["depreciation"] = by.fx.pct_change(fill_method=None)
    # Interest = primary balance - overall balance (net of interest the government receives)
    p["interest"] = p.pb - p.balance
    p["eff_rate"] = p.interest * (1 + p.growth) * (1 + p.deflator) / by.debt.shift(1)
    # External public debt as a proxy for the foreign-currency share.
    p["fx_share"] = (p.ext_public_usd / (p.debt / 100 * p.gdp_usd * 1e9)).clip(0, 1)
    p.loc[p.iso == "ITA", "fx_share"] = 0.0                # not in World Bank debt data; euro debt
    return p.drop(columns=["gdp_ppp", "ppp_rate", "gdp_usd", "ext_public_usd"])


def load():
    return pd.read_csv(PANEL)
