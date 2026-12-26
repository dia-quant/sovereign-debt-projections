"""How the crisis model was chosen: compare options on 2000-2010 only (lower log loss is better)."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from debtmodel import crisis as c
from debtmodel.crisis_data import PANEL
R = c.sample(pd.read_csv(PANEL), 2025); R = R[R.year <= 2010]
SIGNS = {"debt due soon": ["need_reserves", "interest_exports"], "reserves falling": ["reserves_change"], "creditor mix": ["private_share", "variable_share"],
         "debt trend": ["debt_change3"], "currency": ["depreciation"], "arrears trend": ["arrears_change3"], "US interest rates": ["us_rate", "us_rate_change"]}
v1 = dict(make=c.logit, cols=c.BASE, half_life=None)
options = {"first version": v1, **{f"+ {k}": {**v1, "cols": c.BASE + v} for k, v in SIGNS.items()}, "+ all signs": {**v1, "cols": c.BASE + sum(SIGNS.values(), [])}}
options |= {f"half-life {h}": {**v1, "half_life": h} for h in (10, 15, 25)}
options |= {"boosted trees": {**v1, "make": c.boosted}, "blend": {**v1, "make": c.Blend}, "blend, half-life 10": dict(make=c.Blend, cols=c.BASE, half_life=10),
            "logit, half-life 10, trends": dict(make=c.logit, cols=c.COLS, half_life=10), "blend, half-life 10, trends (chosen)": {}}
rows = []
for n, o in options.items():
    b = c.backtest(R, years=range(2000, 2011), **o); rows.append((n, log_loss(b.y, b.p), roc_auc_score(b.y, b.p)))
print(pd.DataFrame(rows, columns=["option", "log loss", "ranking score"]).round(4).sort_values("log loss").to_string(index=False))
