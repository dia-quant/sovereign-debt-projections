"""Write data/decisions.json: evidence behind the choices explained on the landing page.

Needs the raw downloads (run scripts/fetch.py first), because it looks at countries and series we decided not to use.
"""
import json, sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import pandas as pd
from debtmodel import data, model
from debtmodel.scenarios import baseline

LEFT_OUT = ["ARG", "MOZ"]                              # complete forecasts, but too far from the IMF's debt path
g = pd.read_stata(data.RAW / f"GMD_{data.GMD_VERSION}.dta", convert_categoricals=False)
ext = {(r["countryiso3code"], int(r["date"])): r["value"] for r in json.loads((data.RAW / "wb_all" / f"{data.WB['ext_public_usd']}.json").read_text())[1]}
imf = {n: json.loads((data.RAW / f"{c}.json").read_text())["values"][c] for n, c in data.IMF.items()}


def path(iso):
    years = range(2024, 2032)
    x = g[g.ISO3 == iso].set_index("year").reindex(years)
    f = pd.DataFrame({n: pd.Series({int(y): v for y, v in s[iso].items()}) for n, s in imf.items()}).reindex(years)
    p = pd.DataFrame({"growth": f.imf_growth / 100, "pb": f.pb, "debt": f.debt})
    r = x.nGDP / x.rGDP
    p["deflator"] = (r / r.shift() - 1).fillna(f.imf_cpi / 100)
    n = (1 + p.growth) * (1 + p.deflator)
    p["eff_rate"] = (f.pb - f.balance) * n / f.debt.shift()
    p["depreciation"] = n / (1 + f.imf_gdp_usd.pct_change(fill_method=None)) - 1
    p["database"] = x.USDfx.pct_change(fill_method=None)
    return p, min(1, ext[iso, 2025] * x.USDfx[2025] / (f.debt[2025] / 100 * x.nGDP[2025] * 1e6))


gaps, P = {}, data.load()
for iso in data.COUNTRIES:
    _, d0, p, a = baseline(P, iso)
    gaps[iso] = model.project(d0, p, a).iloc[-1] - P[(P.iso == iso) & (P.year == 2031)].debt.item()
for iso in LEFT_OUT:
    p, a = path(iso)
    gaps[iso] = model.project(p.debt[2025], p.loc[2026:2031], a).iloc[-1] - p.debt[2031]
tur = path("TUR")[0].loc[2026:2031]
out = dict(gaps={k: round(float(v), 1) for k, v in gaps.items()},
           fx=dict(country="Turkey", database=[round(100 * float(v), 1) for v in tur.database], implied=[round(100 * float(v), 1) for v in tur.depreciation]))
(ROOT / "data" / "decisions.json").write_text(json.dumps(out)); print(json.dumps(out, indent=1))
