"""Figure 3 - confirmation results on BCI Competition 2020 Track 3 (organisers' held-out test runs, N = 15).
Reads the stored per-participant results (plan_v4/results/sNN_res.npz, sNN_deep.npz). Nothing is recomputed except
means, SEMs and per-participant permutation percentiles. Saves SVG, PDF, 600-dpi PNG and a CSV of every plotted value."""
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
D.to_csv(os.path.join(OUT, "fig3_values.csv"), float_format="%.4f")
sem = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))

ORANGE, DARK = "#d9480f", "0.15"
fig = plt.figure(figsize=(15, 5.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.1, 1.75], wspace=0.28, left=0.05, right=0.99, top=0.83, bottom=0.2)

a = fig.add_subplot(gs[0]); o = D.sort_values("CR").index; x = np.arange(N)
a.vlines(x, D.loc[o, "null_p2_5"], D.loc[o, "null_p97_5"], color="0.8", lw=6, label="permutation null (95% range)")
above = D.loc[o, "CR"] > D.loc[o, "null_p95"]
a.scatter(x[above], D.loc[o, "CR"][above], s=46, c=ORANGE, zorder=3, label="above own null 95th percentile")
a.scatter(x[~above], D.loc[o, "CR"][~above], s=46, facecolors="white", edgecolors=ORANGE, lw=1.5, zorder=3, label="within null range")
a.axhline(CH, ls="--", c="0.35", lw=1); a.axhline(D.CR.mean(), c=ORANGE, lw=1.6)
a.text(N - 0.5, D.CR.mean() + 0.004, "mean %.3f" % D.CR.mean(), ha="right", va="bottom", fontsize=9, color=ORANGE, weight="bold")
a.text(N - 0.5, CH - 0.004, "chance 0.20", ha="right", va="top", fontsize=8.5, color="0.35")
a.set_xticks(x); a.set_xticklabels(["S%02d" % s for s in o], rotation=90, fontsize=8); a.set_ylabel("balanced accuracy", fontsize=10)
a.set_title("A   CORE after eye + muscle regression", loc="left", fontsize=12, weight="bold", pad=20)
a.text(0, 1.02, "%d / %d above 0.20, %d / %d above own null · group p = 0.001 (pre-registered H1)" % ((D.CR > CH).sum(), N, (D.CR > D.null_p95).sum(), N), transform=a.transAxes, fontsize=9, color="0.3")
a.legend(fontsize=7.8, loc="upper left", frameon=False)

def dotplot(a, cols, labels, colors, title, sub):
    xs = np.arange(len(cols))
    for s in D.index: a.plot(xs, D.loc[s, cols].values, c="0.9", lw=0.6, zorder=1)
    for k, c in enumerate(cols):
        v = D[c].values; a.scatter(np.full(N, xs[k]) + np.linspace(-0.12, 0.12, N), v, s=12, c=colors[k], alpha=0.45, lw=0, zorder=2)
        a.errorbar(xs[k] + 0.3, v.mean(), yerr=sem(v), fmt="o", c=colors[k], ms=8, capsize=4, lw=1.8, zorder=3, mec="white", mew=1)
        a.text(xs[k] + 0.3, v.mean() + sem(v) + 0.006, "%.3f" % v.mean(), ha="center", fontsize=8.5, weight="bold", color=colors[k])
    a.axhline(CH, ls="--", c="0.35", lw=1); a.set_xticks(xs + 0.1); a.set_xticklabels(labels, fontsize=8.4)
    a.set_xlim(-0.5, len(cols) - 0.2); a.set_title(title, loc="left", fontsize=12, weight="bold", pad=20); a.text(0, 1.02, sub, transform=a.transAxes, fontsize=9, color="0.3")

b = fig.add_subplot(gs[1], sharey=a)
dotplot(b, ["noCR", "LR", "MDM", "Shallow", "EEGNet"], ["CORE", "LR\n(tangent)", "MDM", "Shallow-\nConvNet", "EEGNet"],
        [ORANGE, DARK, DARK, DARK, DARK], "B   Comparison with baselines", "same held-out test runs · no confound regression")
c = fig.add_subplot(gs[2], sharey=a)
dotplot(c, ["noCR", "sham", "eog", "emg", "CR", "vEOG", "vEMG"],
        ["no\nregression", "sham\nregression", "eye\nregression", "muscle\nregression", "eye + muscle\nregression", "eye signal\nalone", "muscle\nsignal alone"],
        [ORANGE, "#e8833a", "#e8833a", "#e8833a", ORANGE, "#5b6b7f", "#5b6b7f"], "C   Confound controls", "CORE with each regression (orange) · confound signals classified alone (grey)")
c.axvspan(4.65, 6.6, color="0.94", zorder=0); c.text(5.6, 0.985, "confound signals", transform=c.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color="0.4")
lo = min(D[["CR", "noCR", "LR", "MDM", "EEGNet", "Shallow", "sham", "eog", "emg", "vEOG", "vEMG"]].min().min(), D.null_p2_5.min()); hi = D[["CR", "noCR", "LR", "MDM", "sham", "vEMG", "vEOG"]].max().max()
a.set_ylim(np.floor((lo - 0.02) * 20) / 20, np.ceil((hi + 0.03) * 20) / 20)
fig.suptitle("Figure 3. Confirmation results — BCI Competition 2020 Track 3, organisers' held-out test runs (N = 15, 5 phrases)", x=0.05, ha="left", fontsize=14, weight="bold")
fig.text(0.99, 0.015, "Small dots: participants (grey lines join the same participant); large dots: mean ± SEM. Chance = 0.20.", ha="right", fontsize=8, color="0.45")
for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
    p = os.path.join(OUT, "fig3_results." + ext); fig.savefig(p, facecolor="white", **kw); print("saved", p)
print("\nMeans (N = %d):" % N); print(D.drop(columns=["null_p95", "null_p2_5", "null_p97_5"]).mean().round(4).to_string())
print("CORE after eye + muscle regression: %d / %d above 0.20; %d / %d above own permutation 95th percentile" % ((D.CR > CH).sum(), N, (D.CR > D.null_p95).sum(), N))

