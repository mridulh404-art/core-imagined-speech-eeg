"""Figure 1 - CORE model. Exact, reproducible schematic (matplotlib). Saves SVG (editable), PDF and 600-dpi PNG.
Spectra: illustrative 1/f curve with alpha peak at 10 Hz; shaded bands are the exact CORE band edges.
Probability bars are illustrative (they show that buildings disagree and how the equal soft vote combines them)."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc
from matplotlib.colors import to_rgb

OUT = os.environ.get("FIG_DIR", r"G:\PROJECTS\EEG speech\figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "svg.fonttype": "none"})
W, H = 100, 65.625
fig = plt.figure(figsize=(16, 10.5)); cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis("off")
def ax_at(x0, y0, x1, y1): return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
def box(x0, y0, x1, y1, fc, ec, lw=1.0, r=0.6):
    cv.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fc, ec=ec, lw=lw))
def arrow(p, q, c="0.35", lw=1.2, cs="arc3", ms=10):
    cv.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, connectionstyle=cs, shrinkA=0, shrinkB=0))
def mix(c, w, t): return tuple(np.array(to_rgb(c)) * (1 - t) + np.array(to_rgb(w)) * t)
def clean(a):
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.tick_params(labelsize=6.5, length=2, pad=1)

COL = ["#d6455d", "#e8833a", "#d9a90f", "#5a9e3a", "#2a9d8f", "#3a78c2", "#8a5cc7"]
NAME = ["θ power", "α power", "Low-β power", "High-β power", "Covariance", "Wavelet", "Hjorth"]
DESC = ["4–8 Hz, multitaper\nlog-power per channel", "8–13 Hz, multitaper\nlog-power per channel",
        "13–20 Hz, multitaper\nlog-power per channel", "20–30 Hz, multitaper\nlog-power per channel",
        "4–30 Hz channel covariance\n(OAS) → Riemannian\ntangent space", "db4 detail levels D3–D5,\nenergy per channel",
        "activity, mobility,\ncomplexity (4–30 Hz)"]
BAND = [(4, 8), (8, 13), (13, 20), (20, 30)]
PROB = [[35, 15, 20, 15, 15], [20, 15, 35, 15, 15], [30, 20, 15, 20, 15], [20, 15, 15, 15, 35],
        [40, 15, 15, 15, 15], [20, 30, 20, 15, 15], [30, 20, 15, 20, 15]]
rng = np.random.default_rng(7)
TOP, RH, GAP = 58.6, 7.0, 0.75
rows = [(TOP - i * (RH + GAP) - RH, TOP - i * (RH + GAP)) for i in range(7)]
cy = [(b + t) / 2 for b, t in rows]

cv.text(W / 2, 64.2, "Figure 1. CORE: a multi-view ensemble of shrinkage-LDA classifiers", ha="center", va="center", fontsize=17, weight="bold")
for x0, x1, t in ((1, 12, "INPUT"), (14, 41, "FEATURE BUILDINGS (7 views)"), (43, 56, "SHARED PREPARATION"),
                  (58, 76.5, "ONE CLASSIFIER PER BUILDING"), (79, 99, "VOTE AND OUTPUT")):
    box(x0, 59.6, x1, 61.8, "#eef0f3", "#d5d9df", 0.8, 0.5); cv.text((x0 + x1) / 2, 60.7, t, ha="center", va="center", fontsize=9.5, weight="bold")

box(1, 21, 12, 41, "#f7f8fa", "#c4c9d0", 1.0)
cv.text(6.5, 39.4, "Cleaned EEG trial", ha="center", fontsize=10.5, weight="bold", va="center")
a = ax_at(1.8, 26.5, 11.2, 37.8); t = np.linspace(0, 3.1, 400)
for k in range(8):
    s = np.convolve(rng.standard_normal(400), np.ones(6) / 6, "same") + 0.6 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))
    a.plot(t, s * 0.28 + k, c="0.15", lw=0.5)
a.set_xlim(0, 3.1); a.axis("off")
arrow((2, 25.6), (11, 25.6), "0.3", 0.8, ms=7); cv.text(6.5, 24.6, "0–3.1 s", ha="center", fontsize=8.5, va="center")
cv.text(6.5, 22.6, "64 channels × time, 250 Hz", ha="center", fontsize=8, va="center")
cv.plot([12, 13], [31, 31], c="0.35", lw=1.2); cv.plot([13, 13], [cy[-1], cy[0]], c="0.35", lw=1.2)
for c in cy: arrow((13, c), (14, c), ms=8)

f = np.linspace(1, 40, 400); spec = -1.15 * np.log10(f) + 0.55 * np.exp(-(f - 10) ** 2 / (2 * 1.4 ** 2))
for i, ((b, tp), c) in enumerate(zip(rows, cy)):
    col = COL[i]; light = mix(col, "white", 0.88)
    box(14, b, 41, tp, light, mix(col, "white", 0.45), 1.0)
    cv.text(26.2, tp - 1.25, NAME[i], fontsize=11.5, weight="bold", va="center")
    cv.text(26.2, tp - 2.3, DESC[i], fontsize=8.2, va="top", linespacing=1.15)
    if i < 4:
        a = ax_at(16.3, b + 1.35, 25.2, tp - 0.6); a.axvspan(*BAND[i], color=col, alpha=0.30, lw=0)
        a.plot(f, spec, c="0.1", lw=1.1); a.set_xlim(0, 40); a.set_xticks([0, 10, 20, 30, 40]); a.set_yticks([])
        a.set_xlabel("Hz", fontsize=6.5, labelpad=0); a.xaxis.set_label_coords(1.07, 0.02); a.set_ylabel("log power", fontsize=6.5, labelpad=1); clean(a); a.patch.set_alpha(0)
    elif i == 4:
        n = 16; C = np.exp(-np.abs(np.subtract.outer(np.arange(n), np.arange(n))) / 3.0); C = C + 0.15 * (lambda M: (M + M.T) / 2)(rng.standard_normal((n, n))) * (1 - np.eye(n))
        a = ax_at(15.6, b + 1.3, 15.6 + 4.6, b + 5.9); a.imshow(C, cmap="Blues", vmin=-0.3, vmax=1); a.set_xticks([]); a.set_yticks([])
        a.set_xlabel("channel", fontsize=6.5, labelpad=1); a.set_ylabel("channel", fontsize=6.5, labelpad=1)
        arrow((20.6, c - 0.2), (21.4, c - 0.2), "0.3", 0.9, ms=7)
        R, ox, oy = 2.4, 23.7, b + 0.9
        cv.add_patch(Arc((ox, oy), 2 * R, 2 * R, theta1=20, theta2=160, color="0.2", lw=1.1))
        cv.plot([ox - 2.0, ox + 2.0], [oy + R, oy + R], c=col, lw=1.6)
        cv.plot([ox], [oy + R], "o", ms=3.5, c="0.1")
        th = np.deg2rad(55); px, py = ox + R * np.cos(th), oy + R * np.sin(th)
        cv.plot([px], [py], "o", ms=3, c=col); cv.plot([px, px], [py, oy + R], ls=":", c=col, lw=1); cv.plot([px], [oy + R], "o", ms=3, c=col, mfc="white")
        cv.text(ox, oy + R + 0.55, "tangent space", ha="center", fontsize=6.2); cv.text(ox, oy + 0.35, "SPD manifold", ha="center", fontsize=6.2, color="0.3")
    elif i == 5:
        tt = np.linspace(0, 1, 300)
        for k, (lab, fr, e) in enumerate((("D3 16–31 Hz", 24, 0.35), ("D4 8–16 Hz", 12, 1.0), ("D5 4–8 Hz", 6, 0.55))):
            yy = tp - 1.5 - k * 2.0
            cv.text(14.6, yy, lab, fontsize=6.8, va="center")
            a = ax_at(19.0, yy - 0.7, 23.0, yy + 0.7); a.plot(tt, np.sin(2 * np.pi * fr * tt) * (0.5 + 0.5 * np.hanning(300)) + 0.15 * rng.standard_normal(300), c="0.15", lw=0.6); a.axis("off")
            cv.add_patch(plt.Rectangle((23.3, yy - 0.35), 2.5 * e, 0.7, fc=col, ec="none"))
        cv.text(24.55, b + 0.45, "energy", fontsize=6, ha="center", color="0.3")
    else:
        a = ax_at(14.8, tp - 2.3, 25.6, tp - 0.4); tt = np.linspace(0, 1, 300)
        a.plot(tt, np.convolve(rng.standard_normal(300), np.ones(4) / 4, "same") + 0.5 * np.sin(2 * np.pi * 9 * tt), c="0.15", lw=0.6); a.axis("off")
        for k, s in enumerate((r"activity $= \mathrm{var}(x)$", r"mobility $= \sqrt{\mathrm{var}(x')\,/\,\mathrm{var}(x)}$",
                               r"complexity $= \mathrm{mobility}(x')\,/\,\mathrm{mobility}(x)$")):
            cv.text(15.0, tp - 3.1 - k * 1.25, s, fontsize=7.2, va="center")
    arrow((41, c), (43, c), ms=9)
    box(43, b, 56, tp, "#f1f2f4", "#c4c9d0", 1.0)
    cv.text(49.5, tp - 1.25, "z-score (training trials only)", ha="center", fontsize=8.3, weight="bold", va="center")
    arrow((49.5, tp - 1.95), (49.5, tp - 2.75), "0.35", 0.9, ms=7)
    cv.text(49.5, tp - 3.0, "optional: regress out eye (vEOG)\n+ muscle (vEMG) signals,\nfitted on training folds", ha="center", va="top", fontsize=7.6, linespacing=1.2)
    arrow((56, c), (58, c), ms=9)
    box(58, b, 76.5, tp, mix(col, "white", 0.92), col, 1.2)
    cv.text(67.25, tp - 1.05, "Shrinkage LDA (Ledoit–Wolf)", ha="center", fontsize=9.3, weight="bold", va="center")
    a = ax_at(58.7, b + 0.35, 64.9, tp - 1.8); rot = rng.uniform(0, 2 * np.pi / 5)
    ang = rot + 2 * np.pi * np.arange(5) / 5; ctr = np.c_[np.cos(ang), np.sin(ang)]
    for k in range(5):
        p = ctr[k] + 0.22 * rng.standard_normal((14, 2)); a.scatter(p[:, 0], p[:, 1], s=5, color=mix(col, "white", 0.1 + 0.13 * k), lw=0)
    for k in range(5):
        th = rot + 2 * np.pi * (k + 0.5) / 5; a.plot([0, 1.7 * np.cos(th)], [0, 1.7 * np.sin(th)], c="0.25", lw=0.7)
    a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.set_aspect("equal"); a.axis("off")
    cv.text(70.9, tp - 2.1, "class probabilities", ha="center", fontsize=6.8, va="center", color="0.25")
    a = ax_at(66.6, b + 1.3, 75.6, tp - 2.6); pv = np.array(PROB[i]); j = pv.argmax()
    a.bar(range(5), pv, color=[col if k == j else mix(col, "white", 0.55) for k in range(5)], width=0.7)
    a.set_xticks(range(5)); a.set_xticklabels(["H", "HM", "S", "TY", "Y"]); a.set_yticks([]); a.set_ylim(0, 42); clean(a); a.spines["left"].set_visible(False)

box(78.5, 13.2, 99, 58.6, "white", "#c4c9d0", 1.0)
cv.text(88.75, 55.6, "Soft vote — equal-weight\naverage of the 7 probability vectors", ha="center", va="center", fontsize=10.5, weight="bold", linespacing=1.25)
O, R = (88.75, 41.5), 5.2
cv.add_patch(Circle(O, R, fc="white", ec="0.25", lw=1.2))
cv.text(O[0], O[1], r"$\bar{p} = \frac{1}{7}\,\sum_{b=1}^{7}\, p_b$", ha="center", va="center", fontsize=15)
for i, c in enumerate(cy): cv.plot([76.5, 77.6], [c, c], c=COL[i], lw=1.6)
cv.plot([77.6, 77.6], [cy[-1], cy[0]], c="0.35", lw=1.4); arrow((77.6, O[1]), (O[0] - R, O[1]), "0.35", 1.4)
arrow((O[0], O[1] - R), (O[0], 33.6), "0.3", 1.2)
avg = np.mean(PROB, 0)
a = ax_at(80.3, 18.2, 97.4, 32.8); a.bar(range(5), avg, color=["#1f4e9c"] + ["#a9c1e3"] * 4, width=0.65)
for k, v in enumerate(avg): a.text(k, v + 0.6, "%.0f" % round(v), ha="center", fontsize=9)
a.set_xticks(range(5)); a.set_xticklabels(["Hello", "Help me", "Stop", "Thank you", "Yes"], fontsize=8.5); a.set_yticks([]); a.set_ylim(0, 33); clean(a)
a.spines["left"].set_visible(False); a.tick_params(labelsize=8.5)
cv.text(88.75, 14.6, "mean probability (%)", ha="center", fontsize=7.5, color="0.35")
arrow((88.75, 13.2), (88.75, 11.6), "0.3", 1.2)
box(80.5, 6.4, 97, 11.6, "#e9edf3", "#aab3c0", 1.1)
cv.text(88.75, 9.0, "Predicted phrase", ha="center", va="center", fontsize=13, weight="bold")
cv.text(W / 2, 1.6, "Classical multi-view ensemble · ~16k weights fitted in closed form (BCI2020) · no deep layers · no pre-training · same code for every dataset",
        ha="center", va="center", fontsize=10.5, style="italic", color="0.35")
cv.text(99, 0.4, "Spectra and probabilities are illustrative; band edges are exact.", ha="right", fontsize=6.5, color="0.55")
for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
    p = os.path.join(OUT, "fig1_core." + ext); fig.savefig(p, facecolor="white", **kw); print("saved", p)
