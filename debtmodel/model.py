"""Debt dynamics: decomposition, projection, stress tests, simulation.

Law of motion (debt and balances in % of GDP, rates as fractions):

    d[t] = d[t-1] * (1 + i) * (1 + a*e) / ((1+g)*(1+p)) - pb[t] + sfa[t]

i effective interest rate, a foreign-currency share, e depreciation, g real growth,
p GDP deflator inflation, pb primary balance, sfa everything else (stock-flow adjustment).
"""
import numpy as np
import pandas as pd

SHOCKS = ["growth", "deflator", "depreciation", "pb", "sfa"]


def step(d, i, a, e, g, p, pb, sfa=0.0):
    return d * (1 + i) * (1 + a * e) / ((1 + g) * (1 + p)) - pb + sfa


def history(panel, iso, upto=None):
    """One country's history up to a cut-off year, with lagged debt and the SFA residual."""
    h = panel[panel.iso == iso].set_index("year").sort_index()
    if upto is not None:
        h = h.loc[:upto]
    h = h.copy()
    h["debt_prev"], h["fx_share_prev"] = h.debt.shift(1), h.fx_share.shift(1)
    h["sfa"] = h.debt - step(h.debt_prev, h.eff_rate, h.fx_share_prev, h.depreciation,
                             h.growth, h.deflator, h.pb)
    return h


def decompose(h):
    """Split each year's change in debt/GDP into drivers. Columns sum to `change` exactly."""
    n = (1 + h.growth) * (1 + h.deflator)
    d = h.debt_prev
    out = pd.DataFrame({
        "primary_deficit": -h.pb,
        "interest": d * h.eff_rate / n,
        "growth": -d * h.growth / (1 + h.growth),
        "inflation": -d * h.deflator / n,
        "exchange_rate": d * (1 + h.eff_rate) * h.fx_share_prev * h.depreciation / n,
        "other": h.sfa,
    })
    out["change"] = h.debt - h.debt_prev
    return out.dropna()


def project(d0, path, fx_share):
    """Deterministic path. `path` needs columns eff_rate, growth, deflator, depreciation, pb[, sfa]."""
    out, d = [], d0
    for r in path.itertuples():
        d = step(d, r.eff_rate, fx_share, r.depreciation, r.growth, r.deflator, r.pb, getattr(r, "sfa", 0.0))
        out.append(d)
    return pd.Series(out, index=path.index)


def shock_pool(h, window=15):
    """Joint yearly deviations from the window mean, so shocks keep their co-movement."""
    x = h[SHOCKS].dropna().tail(window)
    return x - x.mean()


def simulate(d0, path, fx_share, pool, n=5000, block=2, seed=0, persistent=True):
    """Block-bootstrap historical shocks around the baseline. Returns array (n, years).

    With `persistent`, each path also gets one constant deviation: the average of five
    consecutive historical years. It represents the baseline averages themselves being wrong.
    """
    rng = np.random.default_rng(seed)
    T, m, z = len(path), len(pool), pool.to_numpy()
    starts = rng.integers(0, m, size=(n, T // block + 1))
    idx = ((starts[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :T]
    draws = z[idx]
    if persistent:
        first = rng.integers(0, m, size=n)   # wraps round, so deviations average to zero
        draws = draws + z[(first[:, None] + np.arange(5)) % m].mean(axis=1)[:, None, :]
    s = {k: draws[:, :, j] for j, k in enumerate(SHOCKS)}
    d, out = np.full(n, float(d0)), np.empty((n, T))
    sfa = path["sfa"].to_numpy() if "sfa" in path else np.zeros(T)
    for t, r in enumerate(path.itertuples()):
        d = step(d, r.eff_rate, fx_share, r.depreciation + s["depreciation"][:, t],
                 r.growth + s["growth"][:, t], r.deflator + s["deflator"][:, t],
                 r.pb + s["pb"][:, t], sfa[t] + s["sfa"][:, t])
        d = np.maximum(d, 0)
        out[:, t] = d
    return out


def stress_paths(path, h, start, window=15):
    """Standardised shocks beginning in `start`. Returns {name: shocked path}."""
    sd = h[["growth", "pb"]].dropna().tail(window).std()
    yrs = path.index[path.index >= start]
    two = yrs[:2]

    def growth(p, k=1.0):   p.loc[two, "growth"] -= k * sd.growth
    def fiscal(p, k=1.0):   p.loc[two, "pb"] -= k * sd.pb
    def currency(p, k=1.0): p.loc[start, "depreciation"] += k * 0.30
    def rates(p, k=1.0):    # +200bp on new borrowing; a fifth of the stock reprices each year
        for n, y in enumerate(yrs, 1):
            p.loc[y, "eff_rate"] += k * 0.02 * (1 - 0.8 ** n)

    out = {}
    for name, fs, k in [("Growth", [growth], 1), ("Primary balance", [fiscal], 1),
                        ("Interest rate", [rates], 1), ("Currency", [currency], 1),
                        ("Combined (half size)", [growth, fiscal, rates, currency], 0.5)]:
        p = path.copy()
        for f in fs:
            f(p, k)
        out[name] = p
    return out
