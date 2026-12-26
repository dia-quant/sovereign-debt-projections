"""Chance that a country not already in crisis enters external debt distress within three years."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # small data: threads only get in each other's way

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

AHEAD = 3
FEATURES = {
    "ppg_gdp": "External public debt / GDP", "gov_debt": "Total government debt / GDP", "reserves_debt": "Reserves / external debt",
    "service_exports": "Debt service / exports", "short_share": "Short-term share of external debt", "current_account": "Current account / GDP",
    "gov_balance": "Budget balance / GDP", "growth3": "Growth, 3-year average", "inflation": "Inflation",
    "arrears": "Existing arrears", "past_crisis_years": "Crisis years in the past 15",
    "debt_change3": "Rise in government debt, 3 years", "arrears_change3": "Rise in arrears, 3 years"}
COLS = list(FEATURES)
# How each sign reads when it is in the risky direction, and whether that direction is high (+1) or low (-1)
REASONS = {
    "ppg_gdp": ("high external public debt", 1), "gov_debt": ("high government debt", 1), "reserves_debt": ("low reserves", -1),
    "service_exports": ("heavy debt service", 1), "short_share": ("much short-term debt", 1), "current_account": ("current account deficit", -1),
    "gov_balance": ("budget deficit", -1), "growth3": ("weak growth", -1), "inflation": ("high inflation", 1), "arrears": ("existing arrears", 1),
    "past_crisis_years": ("past crises", 1), "debt_change3": ("rising government debt", 1), "arrears_change3": ("rising arrears", 1)}
BASE = COLS[:11]          # the first version of the model
HALF_LIFE = 10            # years; chosen with the rest of the setup on 2000-2010 only, see scripts/crisis_select.py


class Clip:
    """Limit each column to its 2nd-98th training percentile, so freak values cannot dominate."""
    def fit(self, x, y=None):
        self.lo_, self.hi_ = np.nanpercentile(x, [2, 98], axis=0); return self
    def transform(self, x): return np.clip(x, self.lo_, self.hi_)
    def fit_transform(self, x, y=None): return self.fit(x).transform(x)
    def __sklearn_is_fitted__(self): return hasattr(self, "lo_")


def _compress(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logit():
    return make_pipeline(FunctionTransformer(_compress), Clip(), SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(alpha=10.0, max_iter=1000))


def boosted():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=40, random_state=0)


def sample(panel, last_year):
    """Rows at risk (not in crisis). y = crisis starts within AHEAD years; NaN where that window is not over."""
    p = panel.sort_values(["iso", "year"]).copy()
    s = p.set_index(["iso", "year"]).start
    ahead = pd.concat([s.reindex(pd.MultiIndex.from_arrays([p.iso, p.year + k])).set_axis(p.index) for k in range(1, AHEAD + 1)], axis=1)
    p["y"] = np.where(ahead.isna().any(axis=1) | (p.year + AHEAD > last_year), np.nan, (ahead == True).any(axis=1))  # noqa: E712
    return p[~p.in_crisis & (p[BASE].notna().sum(axis=1) >= 8)]


def weights(year, half_life):
    """Older years count less. Crises were far more common in the 1980s and 1990s than since."""
    w = 0.5 ** ((year.max() - year) / half_life) if half_life else pd.Series(1.0, year.index)
    return (w / w.mean()).to_numpy()


class Blend:
    """Average of the logistic regression and the boosted trees."""
    def fit(self, x, y, w=None):
        self.models = [fit(m(), x, y, w) for m in (logit, boosted)]; return self
    def predict_proba(self, x): return np.mean([m.predict_proba(x) for m in self.models], axis=0)


def fit(model, x, y, w=None):
    if isinstance(model, Blend):
        return model.fit(x, y, w)
    return model.fit(x, y, **({"logisticregression__sample_weight": w} if hasattr(model, "steps") else {"sample_weight": w}))


def backtest(rows, make=Blend, cols=COLS, years=range(2000, 2023), half_life=HALF_LIFE):
    """Predict each year with a model trained only on windows that had closed by then."""
    out = []
    for t in years:
        tr, te = rows[(rows.year <= t - AHEAD) & rows.y.notna()], rows[(rows.year == t) & rows.y.notna()]
        model = fit(make(), tr[cols].to_numpy(), tr.y.to_numpy(), weights(tr.year, half_life))
        out.append(te.assign(p=model.predict_proba(te[cols].to_numpy())[:, 1], base=tr.y.mean()))
    return pd.concat(out)


def flags(b, share=.2):
    """Flag the riskiest `share` of countries each year; count what that catches."""
    f = b.groupby("year").p.rank(pct=True, ascending=False, method="first") <= share
    return pd.Series({"caught": (f & (b.y == 1)).sum() / b.y.sum(), "right when flagged": b.y[f].mean(), "rate overall": b.y.mean()})


def score_now(rows, year):
    """Today's scores. Reasons come from the logistic half: each sign's push on the log-odds versus a typical country."""
    tr, now = rows[rows.y.notna()], rows[rows.year == year]
    x, w = tr[COLS].to_numpy(), weights(tr.year, HALF_LIFE)
    model = fit(Blend(), x, tr.y.to_numpy(), w)
    lin = model.models[0]
    push = pd.DataFrame(lin[:-1].transform(now[COLS].to_numpy()) * lin[-1].coef_[0], columns=COLS, index=now.index).where(now[COLS].notna(), 0)
    # A fitted weight can have the "wrong" sign; such a push affects the score but is not a reason worth quoting.
    sensible = [k for k in COLS if lin[-1].coef_[0][COLS.index(k)] * REASONS[k][1] > 0]
    top = push[sensible].apply(lambda r: ", ".join(REASONS[k][0] for k in r[r > .1].nlargest(3).index) or "none stands out", axis=1)
    out = now[["iso", "country"]].assign(p=model.predict_proba(now[COLS].to_numpy())[:, 1], drivers=top, missing=now[COLS].isna().sum(axis=1))
    return out.sort_values("p", ascending=False).reset_index(drop=True), pd.Series(lin[-1].coef_[0], COLS)
