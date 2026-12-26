"""Do the 80% ranges hold on data they were not built from?"""
import numpy as np
import pandas as pd
from . import ranges


def _apply(train, test):
    unit = ranges.quantiles(train, 1.0, 1.0) / ranges.scale(1.0, 1.0)
    s = ranges.scale(test.debt0, test.vol).to_numpy()
    q = unit.reindex(test.k).to_numpy() * s[:, None]
    return test.assign(p10=q[:, 0], p50=q[:, 1], p90=q[:, 2]).dropna(subset=["p10"])


def new_countries(e, folds=10, seed=0):
    """Each country's ranges come only from other countries (same years)."""
    c = np.sort(e.iso.unique())
    f = e.iso.map(dict(zip(c, np.random.default_rng(seed).permutation(len(c)) % folds)))
    return pd.concat([_apply(e[f != j], e[f == j]) for j in range(folds)])


def later_years(e):
    """Each edition's ranges come only from errors already observable when it was published."""
    return pd.concat([_apply(e[e.year < y], e[e.edition == y]) for y in sorted(e.edition.unique())
                      if (e.year < y).any()])


def country_as_of(e, iso, edition):
    """Strictest version: neither this country nor anything after the edition date."""
    return _apply(e[(e.year < edition) & (e.iso != iso)], e[(e.iso == iso) & (e.edition == edition)])


def coverage(b, by=None):
    hit = b.error.between(b.p10, b.p90)
    return hit.mean() if by is None else hit.groupby(b[by] if isinstance(by, str) else by, observed=True).mean()
