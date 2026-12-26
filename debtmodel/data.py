"""Download the sources and build one tidy country-year panel (data/panel.csv)."""
import json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, PANEL = ROOT / "data" / "raw", ROOT / "data" / "panel.csv"
COUNTRIES = {"GHA": "Ghana", "LKA": "Sri Lanka", "ITA": "Italy", "BRA": "Brazil", "IND": "India",
             "KEN": "Kenya", "EGY": "Egypt", "NGA": "Nigeria", "TUN": "Tunisia", "TUR": "Turkey"}
GMD_VERSION = "2026_09"
GMD_URL = f"https://gmd-releases.s3.ap-southeast-2.amazonaws.com/data/distribute/GMD_{GMD_VERSION}.dta"
WB = {"ext_public_usd": "DT.DOD.DPPG.CD"}
# IMF DataMapper codes: Fiscal Monitor (debt, balances) and World Economic Outlook (the rest)
IMF = {"debt": "G_XWDG_G01_GDP_PT", "balance": "GGXCNL_G01_GDP_PT", "pb": "GGXONLB_G01_GDP_PT",
       "imf_growth": "NGDP_RPCH", "imf_cpi": "PCPIPCH", "imf_gdp_usd": "NGDPD"}
LAST_ACTUAL = 2025
WB_FILE = "{}_" + "-".join(COUNTRIES) + ".json"           # new countries trigger a new download


def _get(url, path):
    # curl, because it honours the proxy/CA settings of whatever machine this runs on
    tmp = path.with_suffix(".part")
    subprocess.run(["curl", "-sSfL", "--retry", "2", "-m", "120", "-o", tmp, url], check=True)
    tmp.replace(path)


def download(refresh=False):
    RAW.mkdir(parents=True, exist_ok=True)
    iso = ";".join(COUNTRIES)
    jobs = [(GMD_URL, RAW / f"GMD_{GMD_VERSION}.dta")] + [
        (f"https://api.worldbank.org/v2/country/{iso}/indicator/{code}?format=json&date=2000:2025&per_page=1000",
         RAW / WB_FILE.format(code)) for code in WB.values()] + [
        (f"https://www.imf.org/external/datamapper/api/v1/{code}", RAW / f"{code}.json") for code in IMF.values()]
    jobs = [j for j in jobs if refresh or not j[1].exists()]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: _get(*j), jobs))


def _wb(name, code):
    rows = json.loads((RAW / WB_FILE.format(code)).read_text())[1]
    return pd.DataFrame([(r["countryiso3code"], int(r["date"]), r["value"]) for r in rows],
                        columns=["iso", "year", name])


def _imf(name, code):
    values = json.loads((RAW / f"{code}.json").read_text())["values"][code]
    return pd.DataFrame([(c, int(y), v) for c in COUNTRIES for y, v in values[c].items()],
                        columns=["iso", "year", name])


def build_panel():
    g = pd.read_stata(RAW / f"GMD_{GMD_VERSION}.dta", convert_categoricals=False)
    g = g[g.ISO3.isin(COUNTRIES) & g.year.between(1999, 2031)]
    p = pd.DataFrame({
        "iso": g.ISO3, "year": g.year.astype(int),
        "ngdp": g.nGDP, "rgdp": g.rGDP, "fx": g.USDfx,
    })
    grid = pd.MultiIndex.from_product([COUNTRIES, range(1999, 2032)], names=["iso", "year"]).to_frame(index=False)
    p = grid.merge(p, how="left")
    for name, code in WB.items():
        p = p.merge(_wb(name, code), on=["iso", "year"], how="left")
    for name, code in IMF.items():
        p = p.merge(_imf(name, code), on=["iso", "year"], how="left")
    return add_ratios(p.sort_values(["iso", "year"]).reset_index(drop=True))


def add_ratios(p):
    """Rates are fractions; debt, balance and pb are % of GDP."""
    by, future = p.groupby("iso"), p.year > LAST_ACTUAL
    p["growth"] = by.rgdp.pct_change(fill_method=None)
    p["deflator"] = (1 + by.ngdp.pct_change(fill_method=None)) / (1 + p.growth) - 1
    p["depreciation"] = by.fx.pct_change(fill_method=None)
    # Forecast years: IMF growth, and the depreciation implied by the IMF's forecast of GDP in dollars. The Global
    # Macro Database's own exchange-rate path joins two forecast vintages, which puts a false jump in 2028.
    # Sri Lanka's deflator is not published there, so use forecast consumer prices.
    p.loc[future, "growth"] = p.imf_growth / 100
    p.loc[future, "deflator"] = p.deflator.fillna(p.imf_cpi / 100)
    p.loc[future, "depreciation"] = ((1 + p.growth) * (1 + p.deflator)
                                  / (1 + by.imf_gdp_usd.pct_change(fill_method=None)) - 1)
    # Interest = primary balance - overall balance (net of interest the government receives)
    p["interest"] = p.pb - p.balance
    p["eff_rate"] = p.interest * (1 + p.growth) * (1 + p.deflator) / by.debt.shift(1)
    # External public debt as a proxy for the foreign-currency share.
    p["fx_share"] = (p.ext_public_usd * p.fx / (p.debt / 100 * p.ngdp * 1e6)).clip(0, 1)
    p.loc[p.iso == "ITA", "fx_share"] = 0.0                # not in World Bank debt data; euro debt
    return p.drop(columns=["imf_growth", "imf_cpi", "imf_gdp_usd", "ext_public_usd"])


def load():
    return pd.read_csv(PANEL)
