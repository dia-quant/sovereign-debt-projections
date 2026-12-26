"""Baseline assumptions, 2026-31. All come from published forecasts; override them in OVERRIDES."""
from .data import LAST_ACTUAL
from .model import history

HORIZON = 2031
# e.g. {"LKA": {"growth": 0.02, "pb": 1.5}} replaces those columns in every projected year
OVERRIDES = {}


def baseline(panel, iso):
    """Returns (history, starting debt, projected assumptions, foreign-currency share)."""
    h = history(panel, iso, LAST_ACTUAL)
    full = panel[panel.iso == iso].set_index("year").sort_index()
    path = full.loc[LAST_ACTUAL + 1:HORIZON, ["growth", "deflator", "depreciation", "eff_rate", "pb"]].copy()
    if path.isna().any().any():
        raise ValueError(f"{iso}: missing forecasts\n{path}")
    for col, v in OVERRIDES.get(iso, {}).items():
        path[col] = v
    return h, h.debt.loc[LAST_ACTUAL], path, h.fx_share.loc[LAST_ACTUAL]
