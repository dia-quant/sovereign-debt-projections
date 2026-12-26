"""Backtest the crisis model, score today's countries, write output/crisis.md and charts."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
from debtmodel import crisis as c
from debtmodel.crisis_data import PANEL
OUT, YEAR = ROOT / "output", 2025
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.bottom": False, "axes.titlelocation": "left", "axes.titleweight": "bold"})
P = pd.read_csv(PANEL); R = c.sample(P, YEAR)
clean = lambda b: b[(b.past_crisis_years == 0) & (b.arrears < 3)]
hist = ["arrears", "past_crisis_years"]
old = dict(make=c.logit, half_life=None)
runs = {"Model": c.backtest(R), "First version": c.backtest(R, cols=c.BASE, **old), "Past crises and arrears only": c.backtest(R, cols=hist, **old),
        "Government debt / GDP only": c.backtest(R, cols=["gov_debt"], **old)}
rows = {}
HOLD = 2013        # nothing from here on was used to choose the model
for n, full in runs.items():
    b = full[full.year >= HOLD]; k = clean(b)
    rows[n] = {"ranking score": auc(b.y, b.p), "no recent history": auc(k.y, k.p), **c.flags(b), "average score": b.p.mean()}
T = pd.DataFrame(rows).T.rename_axis("method"); full = runs["Model"]; L = full[full.year >= HOLD]; K = clean(L)
cal = L.groupby(pd.cut(L.p, [0, .05, .1, .2, .4, 1])).agg(predicted=("p", "mean"), happened=("y", "mean"), cases=("y", "size"))
cal.index = pd.Index(["under 5%", "5-10%", "10-20%", "20-40%", "over 40%"], name="score")
cases = []
for i, y in [("ARG", 2019), ("ECU", 2019), ("LBN", 2019), ("SUR", 2019), ("GHA", 2021), ("LKA", 2021), ("UKR", 2021), ("ETH", 2021)]:
    q = L[L.year == y].reset_index(drop=True); r = q[q.iso == i].iloc[0]
    cases.append((r.country, y, f"{r.p:.0%}", f"{(q.p > r.p).sum() + 1} of {len(q)}"))
cases = pd.DataFrame(cases, columns=["country", "scored at end of", "score", "rank"]).set_index("country")
S, coef = c.score_now(R, YEAR); S.to_csv(OUT / "crisis_scores.csv", index=False, float_format="%.3f")
now = P[P.year == YEAR]; inc = now[now.in_crisis].country.sort_values()
sig = coef.rename(c.FEATURES).sort_values(key=abs, ascending=False).rename_axis("warning sign").to_frame("effect of a one-SD increase (log-odds)")

def barh(ax, lab, val, title, color=BLUE):
    ax.barh(range(len(val)), val, height=.6, color=color); ax.set_yticks(range(len(val)), lab); ax.invert_yaxis(); ax.set_xticks([]); ax.tick_params(length=0)
    for k, v in enumerate(val): ax.text(v + max(val) * .015, k, f"{v:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, max(val) * 1.12); ax.set_title(title, fontsize=11)
top = S.head(20)
fig, ax = plt.subplots(figsize=(8, 6.2), layout="constrained"); barh(ax, top.country, top.p, "Highest scores: chance of external debt distress starting in 2026-28")
fig.savefig(OUT / "5_crisis_scores.png", dpi=200, facecolor="white"); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 2.5), layout="constrained")
barh(ax, T.index, T.caught, "Crises caught when flagging the riskiest fifth of countries each year, 2013-2022", [BLUE] + [MUTE] * 3)
fig.savefig(OUT / "6_crisis_backtest.png", dpi=200, facecolor="white"); plt.close(fig)

def md(t):
    f = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v); t = t.reset_index()
    return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(f, r)) + " |" for r in t.itertuples(index=False)])
show = S.head(20).assign(p=lambda x: (100 * x.p).round().astype(int).astype(str) + "%").set_index("country").drop(columns="iso").rename(columns={"p": "score", "drivers": "main reasons", "missing": "signs missing"})
(OUT / "crisis.md").write_text("\n\n".join(["# Crisis model results", f"Score: chance that external debt distress starts within three years, using data to {YEAR}. "
 "A statistical score, not a rating or a forecast of default.", "## Highest scores now", md(show), "![](5_crisis_scores.png)",
 f"Already in distress, so not scored ({len(inc)}): " + ", ".join(inc) + ".", "## Test on 2013-2022", "The model was chosen using 2000-2010 only. Each year is scored by a model trained only on outcomes known by then.",
 "Ranking score: chance that a country heading into crisis is ranked above one that is not (0.5 = coin toss). Caught and right-when-flagged use the riskiest fifth each year.",
 md(T), "![](6_crisis_backtest.png)", "## Are the percentages right?", md(cal), "## Known cases, scored just before", md(cases), "## Warning signs (logistic half of the model)", md(sig)]) + "\n")
print(T.round(2).to_string()); print("clean-history cases", len(K), "positives", int(K.y.sum()), "countries", K[K.y == 1].iso.nunique())
print(cal.round(3).to_string()); print(cases.to_string()); print(show.to_string()); print("in crisis:", ", ".join(inc)); print(S[S.iso.isin(["BRA", "IND"])].assign(rank=lambda x: x.index + 1).to_string(), len(S)); print(sig.round(2).to_string())
