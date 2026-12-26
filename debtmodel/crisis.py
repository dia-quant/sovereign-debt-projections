"""Chance that a country not already in crisis enters external debt distress within three years."""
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
    "arrears": "Existing arrears", "past_crisis_years": "Crisis years in the past 15"}
COLS = list(FEATURES)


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
    return p[~p.in_crisis & (p[COLS].notna().sum(axis=1) >= 8)]


def backtest(rows, make=logit, cols=COLS, years=range(2000, 2023)):
    """Predict each year with a model trained only on windows that had closed by then."""
    out = []
    for t in years:
        tr, te = rows[(rows.year <= t - AHEAD) & rows.y.notna()], rows[(rows.year == t) & rows.y.notna()]
        fit = make().fit(tr[cols].to_numpy(), tr.y.to_numpy())
        out.append(te.assign(p=fit.predict_proba(te[cols].to_numpy())[:, 1], base=tr.y.mean()))
    return pd.concat(out)


def flags(b, share=.2):
    """Flag the riskiest `share` of countries each year; count what that catches."""
    f = b.groupby("year").p.rank(pct=True, ascending=False, method="first") <= share
    return pd.Series({"caught": (f & (b.y == 1)).sum() / b.y.sum(), "right when flagged": b.y[f].mean(), "rate overall": b.y.mean()})


def score_now(rows, year):
    """Today's scores, plus each feature's push on the log-odds relative to the average training country."""
    tr, now = rows[rows.y.notna()], rows[rows.year == year]
    fit = logit().fit(tr[COLS].to_numpy(), tr.y.to_numpy())
    z = fit[:-1].transform(now[COLS].to_numpy())
    push = pd.DataFrame(z * fit[-1].coef_[0], columns=COLS, index=now.index).where(now[COLS].notna(), 0)
    top = push.apply(lambda r: ", ".join(FEATURES[c] for c in r[r > .1].nlargest(3).index) or "none stands out", axis=1)
    out = now[["iso", "country"]].assign(p=fit.predict_proba(now[COLS].to_numpy())[:, 1], drivers=top, missing=now[COLS].isna().sum(axis=1))
    return out.sort_values("p", ascending=False).reset_index(drop=True), pd.Series(fit[-1].coef_[0], COLS)
