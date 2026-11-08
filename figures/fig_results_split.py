"""Results figures, one per file (BCI Competition 2020 Track 3, organisers' held-out test runs, N = 15).
Reads plan_v4/results/sNN_res.npz and sNN_deep.npz. Saves res1_main, res2_baselines, res3_controls as SVG, PDF, 600-dpi PNG."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = os.environ.get("V4_DIR", r"G:\PROJECTS\EEG speech\plan_v4"); RES = os.path.join(B, "results")
OUT = os.environ.get("FIG_DIR", r"G:\PROJECTS\EEG speech\figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
CH = 0.20
rows, nulls = [], []
for s in range(1, 16):
    r = np.load(os.path.join(RES, "s%02d_res.npz" % s)); d = np.load(os.path.join(RES, "s%02d_deep.npz" % s))
    g = lambda f, k: float(np.mean(f["primary__%s__obs" % k]))
    rows.append(dict(S=s, CR=g(r, "CORE2_CR"), noCR=g(r, "CORE2_noCR"), sham=g(r, "CORE2_sham"), eog=g(r, "CORE2_CR_eog"), emg=g(r, "CORE2_CR_emg"),
                     LR=g(r, "LR_cov"), MDM=g(r, "MDM"), EEGNet=g(d, "EEGNet"), Shallow=g(d, "ShallowConvNet"), vEOG=g(r, "vEOG22"), vEMG=g(r, "vEMG12")))
    nulls.append(np.asarray(r["primary__CORE2_CR__null"], float))
D = pd.DataFrame(rows).set_index("S"); NUL = np.array(nulls); N = len(D)
D["null_p95"] = np.percentile(NUL, 95, axis=1); D["null_p2_5"] = np.percentile(NUL, 2.5, axis=1); D["null_p97_5"] = np.percentile(NUL, 97.5, axis=1)
D.to_csv(os.path.join(OUT, "results_values.csv"), float_format="%.4f")
sem = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))
ORANGE, DARK = "#d9480f", "0.15"
ALL = ["CR", "noCR", "LR", "MDM", "EEGNet", "Shallow", "sham", "eog", "emg", "vEOG", "vEMG"]
YLIM = (np.floor((min(D[ALL].min().min(), D.null_p2_5.min()) - 0.02) * 20) / 20, np.ceil((max(D[ALL].max().max(), D.null_p97_5.max()) + 0.03) * 20) / 20)

def save(fig, name):
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
        p = os.path.join(OUT, name + "." + ext); fig.savefig(p, facecolor="white", bbox_inches="tight", pad_inches=0.08, **kw); print("saved", p)
    plt.close(fig)
def head(a, title, sub):
    a.set_title(title, loc="left", fontsize=13, weight="bold", pad=22); a.text(0, 1.025, sub, transform=a.transAxes, fontsize=9.5, color="0.3")

fig, a = plt.subplots(figsize=(6.4, 4.8)); o = D.sort_values("CR").index; x = np.arange(N)
a.vlines(x, D.loc[o, "null_p2_5"], D.loc[o, "null_p97_5"], color="0.82", lw=7, label="permutation null (95% range)")
above = (D.loc[o, "CR"] > D.loc[o, "null_p95"]).values
a.scatter(x[above], D.loc[o, "CR"].values[above], s=55, c=ORANGE, zorder=3, label="above own null 95th percentile")
a.scatter(x[~above], D.loc[o, "CR"].values[~above], s=55, facecolors="white", edgecolors=ORANGE, lw=1.6, zorder=3, label="within null range")
a.axhline(CH, ls="--", c="0.35", lw=1); a.axhline(D.CR.mean(), c=ORANGE, lw=1.8)
a.text(N - 0.5, D.CR.mean() + 0.004, "mean %.3f" % D.CR.mean(), ha="right", va="bottom", fontsize=10, color=ORANGE, weight="bold")
a.text(N - 0.5, CH - 0.004, "chance 0.20", ha="right", va="top", fontsize=9, color="0.35")
a.set_xticks(x); a.set_xticklabels(["S%02d" % s for s in o], rotation=90, fontsize=9); a.set_ylabel("balanced accuracy", fontsize=11); a.set_ylim(*YLIM)
head(a, "CORE after eye + muscle regression",
     "%d / %d above 0.20 · %d / %d above own null · group p = 0.001 (pre-registered H1)" % ((D.CR > CH).sum(), N, (D.CR > D.null_p95).sum(), N))
a.legend(fontsize=8.5, loc="upper left", frameon=False)
save(fig, "res1_main")

def dotplot(a, cols, labels, colors):
    xs = np.arange(len(cols))
    for s in D.index: a.plot(xs, D.loc[s, cols].values, c="0.9", lw=0.6, zorder=1)
    for k, c in enumerate(cols):
        v = D[c].values; a.scatter(np.full(N, xs[k]) + np.linspace(-0.12, 0.12, N), v, s=14, c=colors[k], alpha=0.45, lw=0, zorder=2)
        a.errorbar(xs[k] + 0.3, v.mean(), yerr=sem(v), fmt="o", c=colors[k], ms=9, capsize=4, lw=1.8, zorder=3, mec="white", mew=1)
        a.text(xs[k] + 0.3, v.mean() + sem(v) + 0.006, "%.3f" % v.mean(), ha="center", fontsize=9.5, weight="bold", color=colors[k])
    a.axhline(CH, ls="--", c="0.35", lw=1); a.set_xticks(xs + 0.1); a.set_xticklabels(labels, fontsize=9.5)
    a.set_xlim(-0.5, len(cols) - 0.2); a.set_ylim(*YLIM); a.set_ylabel("balanced accuracy", fontsize=11)
    a.text(len(cols) - 0.25, CH - 0.004, "chance 0.20", ha="right", va="top", fontsize=9, color="0.35")
    a.text(1.0, -0.2, "small dots: participants (lines join the same participant) · large dots: mean ± SEM", transform=a.transAxes, ha="right", fontsize=8, color="0.45")

fig, a = plt.subplots(figsize=(6.0, 4.8))
dotplot(a, ["noCR", "LR", "MDM", "Shallow", "EEGNet"], ["CORE", "LR\n(tangent)", "MDM", "Shallow-\nConvNet", "EEGNet"], [ORANGE, DARK, DARK, DARK, DARK])
head(a, "Comparison with baselines", "same held-out test runs · no confound regression for any model")
save(fig, "res2_baselines")

fig, a = plt.subplots(figsize=(8.4, 4.8))
dotplot(a, ["noCR", "sham", "eog", "emg", "CR", "vEOG", "vEMG"],
        ["no\nregression", "sham\nregression", "eye\nregression", "muscle\nregression", "eye + muscle\nregression", "eye signal\nalone", "muscle\nsignal alone"],
        [ORANGE, "#e8833a", "#e8833a", "#e8833a", ORANGE, "#5b6b7f", "#5b6b7f"])
a.axvspan(4.65, 6.6, color="0.94", zorder=0); a.text(5.6, 0.985, "confound signals", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="0.4")
head(a, "Confound controls", "CORE with each regression (orange) · eye and muscle signals classified alone (grey)")
save(fig, "res3_controls")
print("\nMeans (N = %d):" % N); print(D[ALL].mean().round(4).to_string())
