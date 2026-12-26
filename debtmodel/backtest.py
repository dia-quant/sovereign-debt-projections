"""Pretend it is year T, use only data up to T, and compare the 1-5 year fan with what happened.

Limits: data are today's revised figures, not what was published in year T, and the
assumptions are mechanical trailing averages, not a forecaster's judgement.
"""
import numpy as np
import pandas as pd
from .model import history, shock_pool, simulate


def run(panel, isos, origins=range(2012, 2025), horizon=5, avg=5, n=2000, persistent=True):
    rows = []
    for iso in isos:
        actual = panel[panel.iso == iso].set_index("year").debt
        for T in origins:
            h = history(panel, iso, T)
            pool = shock_pool(h)
            if len(pool) < 10 or pool.index[-1] != T:
                continue
            m = h.loc[T - avg + 1:T, ["growth", "deflator", "depreciation", "pb"]].mean()
            path = pd.DataFrame([m] * horizon, index=range(T + 1, T + horizon + 1))
            path["eff_rate"] = h.eff_rate.loc[T]
            sims = simulate(h.debt.loc[T], path, h.fx_share.loc[T], pool, n=n, seed=T, persistent=persistent)
            q = np.percentile(sims, [10, 50, 90], axis=0)
            for k, y in enumerate(path.index):
                if y <= 2025 and pd.notna(actual.get(y)):
                    rows.append((iso, T, y, y - T, actual[y], h.debt.loc[T], *q[:, k],
                                 (sims[:, k] > h.debt.loc[T] + 10).mean()))
    return pd.DataFrame(rows, columns=["iso", "origin", "year", "h", "actual", "naive",
                                       "p10", "p50", "p90", "prob_up10"])


def summary(b):
    b = b.assign(inside=b.actual.between(b.p10, b.p90), err=b.p50 - b.actual,
                 abs_model=(b.p50 - b.actual).abs(), abs_naive=(b.naive - b.actual).abs())
    agg = dict(n=("err", "size"), coverage80=("inside", "mean"), bias=("err", "mean"),
               mae_model=("abs_model", "mean"), mae_no_change=("abs_naive", "mean"))
    return b.groupby("h").agg(**agg), b.groupby("iso").agg(**agg)
