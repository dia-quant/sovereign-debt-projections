"""Write data/decisions.json: how far our 2031 debt ends from the IMF's, for countries we picked and two we left out.

Needs the raw downloads (run scripts/fetch.py first).
"""
import json, sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from debtmodel import data, model
from debtmodel.scenarios import baseline

LEFT_OUT = {"ARG": "Argentina", "MOZ": "Mozambique"}    # complete forecasts, but too far from the IMF's debt path
countries = {**data.COUNTRIES, **LEFT_OUT}
P, gaps = data.build_panel(countries), {}
for iso in countries:
    _, d0, p, a = baseline(P, iso)
    gaps[iso] = round(float(model.project(d0, p, a).iloc[-1] - P[(P.iso == iso) & (P.year == 2031)].debt.item()), 1)
(ROOT / "data" / "decisions.json").write_text(json.dumps(dict(gaps=gaps))); print(gaps)
