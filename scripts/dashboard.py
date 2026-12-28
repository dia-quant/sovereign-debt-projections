"""Write output/dashboard.html: one self-contained page built from the current results.

Run scripts/report.py and scripts/crisis_report.py first.
"""
import json, os, sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd
from debtmodel import backtest, crisis, model, ranges
from debtmodel.crisis_data import PANEL
from debtmodel.data import COUNTRIES, load
from debtmodel.scenarios import baseline

P, E = load(), ranges.load()
COLS = ["growth", "deflator", "depreciation", "eff_rate", "pb"]
later = backtest.later_years(E); cov = lambda x: f"{backtest.coverage(x):.0%}"
r = lambda s, n=2: [round(float(v), n) for v in s]


def country(iso, name):
    h, d0, path, share = baseline(P, iso)
    debt = P[P.iso == iso].set_index("year").debt
    imf, vol = debt.loc[2026:2031], ranges.volatility(debt, 2026)
    q = ranges.quantiles(E, d0, vol).to_numpy() + imf.to_numpy()[:, None]
    paths = {"None": path, **model.stress_paths(path, h, 2027)}
    drivers = model.decompose(h).loc[2015:].sum().drop("change")
    return dict(name=name, held=round(float(backtest.coverage(later[later.iso == iso])), 3), scale=round(float(ranges.scale(d0, vol)), 4), d0=float(d0), fx_share=float(share), hist=[[int(y), round(float(v), 2)] for y, v in debt.loc[2010:2025].items()],
                imf=r(imf), p10=r(q[:, 0].clip(0)), p90=r(q[:, 2]), up=round(float(ranges.prob_above(E, d0, vol, 6, d0 - imf.iloc[-1])), 3),
                drivers={k: round(float(v), 2) for k, v in drivers.items()},
                paths={k: [[round(float(v), 7) for v in row] for row in p[COLS].to_numpy()] for k, p in paths.items()})


panel = pd.read_csv(PANEL)
rows = crisis.sample(panel, 2025)
scores = pd.read_csv(ROOT / "output" / "crisis_scores.csv")
scores["rank"] = scores.index + 1
b = crisis.backtest(rows, years=range(2013, 2023)); f = crisis.flags(b)
score = lambda iso, y: f"{b[(b.iso == iso) & (b.year == y)].p.item():.0%}"
now = panel[panel.year == 2025]
misses = ranges.sample_misses(E)
data = dict(misses=[[c, int(e), [round(float(v), 3) for v in row]] for (c, e), row in zip(misses.index, misses.to_numpy())],
            miss_count=int(E[E.k == 6].shape[0]), countries={i: country(i, n) for i, n in COUNTRIES.items()}, risk=scores.to_dict("records"),
            in_crisis=now[now.in_crisis].sort_values("country")[["iso", "country"]].to_dict("records"), map=json.loads((ROOT / "dashboard" / "map.json").read_text()),
            trust=dict(covAll=cov(later), hit=f"{f['caught']:.0%}",
                       right=f"{f['right when flagged']:.0%}", lbn=score("LBN", 2019), gha=score("GHA", 2021)))
html = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
out = ROOT / "output" / "dashboard.html"
out.write_text(html.replace("/*DATA*/", json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")), encoding="utf-8")
print(out, f"{out.stat().st_size / 1e3:.0f} KB", data["trust"])
