"""Ranges built from how wrong past IMF debt forecasts turned out to be.

For each archived World Economic Outlook, compare the forecast *change* in debt/GDP since the last completed
year with the change that happened. Changes, not levels, so that later redefinitions of debt do not count as errors.
Errors are divided by a country scale (debt level and past volatility), pooled across countries by years ahead,
and the 10th-90th percentiles are scaled back up for the country being projected.
"""
import json, re, time
import numpy as np
import pandas as pd
from .data import RAW, ROOT, LAST_ACTUAL, _get

ERRORS = ROOT / "data" / "forecast_errors.csv"
CODE, MAX_K = "GGXWDG_NGDP", 6
# One edition a year, autumn where it can still be downloaded. 2014 and 2020 onwards are no longer available.
EDITIONS = ["2010Oct", "2011Apr", "2012Oct", "2013Oct", "2015Oct", "2016Oct", "2017Apr", "2018Oct", "2019Oct"]


def download(refresh=False):
    (RAW / "weo").mkdir(parents=True, exist_ok=True)
    jobs = [(f"https://www.imf.org/external/datamapper/api/v1/{CODE}", RAW / f"{CODE}.json")]
    for e in EDITIONS:
        n = "01" if e.endswith("Apr") else "02"
        jobs.append((f"https://www.imf.org/external/pubs/ft/weo/{e[:4]}/{n}/weodata/WEO{e[4:]}{e[:4]}all.xls",
                     RAW / "weo" / f"{e}.tsv"))
    for url, path in jobs:
        if refresh or not path.exists():
            _get(url, path)
            time.sleep(5)              # the site limits rapid requests


def volatility(debt, edition):
    """Average absolute yearly change in debt/GDP over the ten years before the forecast (needs five)."""
    x = debt.reindex(range(edition - 11, edition)).diff().dropna()
    return x.abs().clip(upper=30).mean() if len(x) >= 5 else np.nan


def scale(debt0, vol):
    return np.sqrt((10 + 0.2 * np.minimum(debt0, 200)) * (2 + vol))


def _number(s):
    s = s.strip().replace(",", "")
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else np.nan


def build_errors():
    actual = {c: pd.Series({int(y): v for y, v in s.items() if v is not None}, dtype=float)
              for c, s in json.loads((RAW / f"{CODE}.json").read_text())["values"][CODE].items()}
    rows = []
    for e in EDITIONS:
        ed = int(e[:4])
        lines = (RAW / "weo" / f"{e}.tsv").read_text(encoding="latin-1").splitlines()
        head = lines[0].split("\t")
        col, iso, code = {int(h): i for i, h in enumerate(head) if h.isdigit()}, head.index("ISO"), head.index("WEO Subject Code")
        country = head.index("Country")
        n = 0
        for r in (l.split("\t") for l in lines[1:]):
            if len(r) <= code or r[code] != CODE or r[iso] not in actual:
                continue
            n += 1
            a, f0 = actual[r[iso]], _number(r[col[ed - 1]])
            a0, vol = a.get(ed - 1, np.nan), volatility(a, ed)
            for k in range(1, MAX_K + 1):
                y = ed - 1 + k
                f = _number(r[col[y]]) if y in col else np.nan
                if y <= LAST_ACTUAL:
                    rows.append((r[iso], r[country].strip('" '), ed, k, y, f0, f, vol, (a.get(y, np.nan) - a0) - (f - f0)))
        if n < 100:
            raise ValueError(f"{e}: only {n} debt series found; is the download a real data file?")
    return pd.DataFrame(rows, columns=["iso", "country", "edition", "k", "year", "debt0", "forecast", "vol", "error"]).dropna()


def load():
    return pd.read_csv(ERRORS)


def quantiles(errors, debt0, vol, qs=(.1, .5, .9)):
    """Offsets from the forecast. Rows: years ahead 1..6 (NaN where there is too little history)."""
    r = errors.error / scale(errors.debt0, errors.vol)
    out = pd.DataFrame({q: r.groupby(errors.k).quantile(q) for q in qs})
    out[r.groupby(errors.k).size() < 50] = np.nan
    return out.reindex(range(1, MAX_K + 1)) * scale(debt0, vol)


def sample_misses(errors, n=150):
    """n complete six-year error paths (in scale units), evenly spaced by size of the final error.

    Even spacing keeps the drawn lines faithful: a tenth end above the 90th percentile and a tenth below the 10th.
    """
    x = errors.assign(unit=errors.error / scale(errors.debt0, errors.vol))
    w = x.pivot(index=["country", "edition"], columns="k", values="unit").dropna().sort_values(MAX_K)
    return w.iloc[((np.arange(n) + .5) / n * len(w)).astype(int)]


def prob_above(errors, debt0, vol, k, gap):
    """Chance that the outcome exceeds the forecast by more than `gap` points, k years ahead."""
    x = errors[errors.k == k]
    return (x.error / scale(x.debt0, x.vol) * scale(debt0, vol) > gap).mean()
