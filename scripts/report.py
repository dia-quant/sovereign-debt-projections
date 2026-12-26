"""Run everything; write charts, CSVs and output/results.md."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from debtmodel import model as m, backtest, ranges
from debtmodel.data import load, COUNTRIES
from debtmodel.scenarios import baseline
OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTE,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.axisbelow": True, "lines.solid_capstyle": "round"})
P, E = load(), ranges.load(); R, proj, stress, drivers = {}, [], [], []
for iso, name in COUNTRIES.items():
    h, d0, p, a = baseline(P, iso)
    src = P[P.iso == iso].set_index("year").debt
    base = m.project(d0, p, a)
    vol, imf = ranges.volatility(src, 2026), src.reindex(p.index)
    q = (ranges.quantiles(E, d0, vol).to_numpy() + imf.to_numpy()[:, None]).T.clip(0)
    up = ranges.prob_above(E, d0, vol, len(p), d0 - imf.iloc[-1])
    R[iso] = dict(h=h, d0=d0, base=base, q=q, src=src)
    proj.append(pd.DataFrame(dict(country=name, year=p.index, baseline=base, p10=q[0], median=q[1], p90=q[2],
                                  imf_forecast=imf, chance_above_2025=np.where(p.index == 2031, up, np.nan))))
    s = {k: m.project(d0, v, a).iloc[-1] - base.iloc[-1] for k, v in m.stress_paths(p, h, 2027).items()}
    stress.append(pd.Series(s, name=name))
    x = m.decompose(h); drivers.append(x.loc[2015:].sum().rename(f"{name} ({max(2015, x.index[0])}-{x.index[-1]})"))
proj, stress, drivers = pd.concat(proj), pd.DataFrame(stress), pd.DataFrame(drivers)
nc, ly = backtest.new_countries(E), backtest.later_years(E)
cov = lambda by: pd.DataFrame({"unseen countries": backtest.coverage(nc, by(nc)), "later years": backtest.coverage(ly, by(ly))})
cover = pd.concat([pd.DataFrame({"unseen countries": backtest.coverage(nc), "later years": backtest.coverage(ly)}, index=["All"]),
                   cov(lambda x: x.k.map("{} years ahead".format)), cov(lambda x: pd.cut(x.debt0, [0, 40, 80, 1e4], labels=["Debt under 40", "Debt 40-80", "Debt over 80"])),
                   cov(lambda x: x.iso.where(x.iso.isin(COUNTRIES)).map(COUNTRIES))]).rename_axis("group")
bias = E.groupby("k").error.agg(median="median", p10=lambda x: x.quantile(.1), p90=lambda x: x.quantile(.9)).assign(
    median_before_2020=E[E.year < 2020].groupby("k").error.median(), forecasts=E.groupby("k").size()).rename_axis("years ahead")
for n, t in dict(projections=proj, stress=stress, drivers=drivers, coverage=cover).items():
    t.to_csv(OUT / f"{n}.csv", float_format="%.3f", index=n in ("stress", "drivers", "coverage"))

def save(fig, n): fig.savefig(OUT / n, dpi=200, facecolor="white"); plt.close(fig)

fig, axs = plt.subplots(3, 4, figsize=(14, 10), layout="constrained")
for ax, (iso, name) in zip(axs.flat, COUNTRIES.items()):
    r = R[iso]; hist = r["src"].loc[2010:2025].copy(); hist.loc[2025] = r["d0"]
    yrs = [2025, *r["base"].index]; f = lambda v: [r["d0"], *v]
    ax.fill_between(yrs, f(r["q"][0]), f(r["q"][2]), color=ORANGE, alpha=.18, lw=0, label="80% range, from past IMF errors")
    ax.plot(hist.index, hist, color=INK, lw=2, label="Debt to 2025")
    ax.plot(yrs, f(r["base"]), color=BLUE, lw=2, label="Our baseline")
    ax.plot(yrs, r["src"].loc[yrs], color=ORANGE, lw=2, label="IMF forecast")
    ax.set_title(name); ax.set_ylim(0, 200); ax.set_xticks([2010, 2015, 2020, 2025, 2031]); ax.grid(axis="y", color=GRID, lw=.8)
[ax.axis("off") for ax in axs.flat[len(COUNTRIES):]]; axs.flat[-2].legend(*axs.flat[0].get_legend_handles_labels(), loc="center left", frameon=False, fontsize=11)
fig.suptitle("Government debt, % of GDP", x=.01, ha="left", fontsize=14); save(fig, "1_projections.png")

def bars(df, title, fname, labels):
    fig, axs = plt.subplots(2, 5, figsize=(13, 6.8), sharey=True, sharex=True, layout="constrained")
    lim = df.abs().to_numpy().max() * 1.35
    for ax, (n, r) in zip(axs.flat, df.iterrows()):
        ax.barh(range(len(r)), r, height=.5, color=[ORANGE if v > 0 else BLUE for v in r])
        for i, v in enumerate(r): ax.text(v + np.sign(v or 1) * lim * .03, i, f"{v:+.0f}" if abs(v) >= .5 else "0", va="center", ha="left" if v >= 0 else "right", fontsize=9)
        ax.axvline(0, color=MUTE, lw=.8); ax.set_title(n.replace(" (", "\n("), fontsize=10.5); ax.set_xlim(-lim if (df < -.5).any().any() else 0, lim)
        ax.set_yticks(range(len(r)), labels); ax.invert_yaxis() if ax is axs.flat[0] else None; ax.tick_params(length=0); ax.set_xticks([])
    fig.suptitle(title, x=.01, ha="left", fontsize=13); save(fig, fname)
bars(drivers.drop(columns="change"), "What moved debt since 2015 (sum of yearly contributions, points of GDP; orange raised debt, blue lowered it)", "2_drivers.png",
     ["Primary deficit", "Interest", "Growth", "Inflation", "Exchange rate", "Other / unexplained"])
bars(stress, "Extra debt in 2031 under each stress test (points of GDP above baseline)", "3_stress.png", list(stress.columns))

act = R["LKA"]["src"].loc[2010:2025]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained"); sl = []
for ax, T in zip(axs, (2016, 2019)):
    g = backtest.country_as_of(E, "LKA", T); d = act.loc[T - 1]; f = d + g.forecast - g.debt0; x = [T - 1, *g.year]
    ax.fill_between(x, [d, *(f + g.p10)], [d, *(f + g.p90)], color=ORANGE, alpha=.18, lw=0, label="80% range, from errors known then")
    ax.plot(x, [d, *f], color=ORANGE, lw=2, label="IMF forecast at the time"); ax.plot(act.index, act, color=INK, lw=2, label="Actual")
    ax.axvline(2022, color=MUTE, lw=1.2, ls=(0, (5, 3))); ax.text(2022.15, 45, "2022 default", color=MUTE)
    ax.set_ylim(40, 140); ax.grid(axis="y", color=GRID, lw=.8); ax.set_title(f"Seen from {T}")
    sl.append(pd.DataFrame(dict(edition=T, year=g.year, forecast=f, p10=f + g.p10, p90=f + g.p90, actual=act.reindex(g.year).to_numpy())))
axs[0].legend(frameon=False, loc="upper left"); fig.suptitle("Sri Lanka: government debt, % of GDP", x=.01, ha="left", fontsize=13); save(fig, "4_backtest_sri_lanka.png")
sl = pd.concat(sl).set_index("edition")

def md(t, d=1):
    t = t.rename_axis(t.index.name or "country").reset_index(); f = lambda v: "–" if isinstance(v, float) and np.isnan(v) else f"{v:.{d}f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(f, r)) + " |" for r in t.itertuples(index=False)])
start = pd.Series({n: R[i]["d0"] for i, n in COUNTRIES.items()}, name="debt 2025")
end = proj[proj.year == 2031].drop(columns="year").set_index("country"); end.insert(0, "2025", start); end["chance_above_2025"] = [f"{v:.0%}" for v in end.chance_above_2025]
(OUT / "results.md").write_text("\n\n".join(["# Results", "Debt is general government gross debt, % of GDP.", "## 2031 projections", md(end), "![](1_projections.png)",
 "## Drivers since 2015", md(drivers), "![](2_drivers.png)", "## Stress tests: 2031 debt above baseline", md(stress), "![](3_stress.png)",
 "## How wrong past IMF forecasts were (points of GDP; positive means debt ended higher)", md(bias),
 "## Share of outcomes inside the 80% range", md(cover, 2), "## Sri Lanka as seen at the time", md(sl), "![](4_backtest_sri_lanka.png)"]) + "\n")
