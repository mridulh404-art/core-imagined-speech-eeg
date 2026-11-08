"""Figure 2 - study workflow (portrait). Exact, reproducible schematic (matplotlib). Saves SVG (editable), PDF, 600-dpi PNG.
EEG traces and icons are illustrative."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle, Arc
from matplotlib.colors import to_rgb

OUT = os.environ.get("FIG_DIR", r"G:\PROJECTS\EEG speech\figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none"})
W, H = 80, 100
fig = plt.figure(figsize=(10, 12.5)); cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H); cv.axis("off")
def mix(c, t): return tuple(np.array(to_rgb(c)) * (1 - t) + t)
def box(x0, y0, x1, y1, fc, ec, lw=1.2, r=1.6, z=1):
    cv.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fc, ec=ec, lw=lw, zorder=z))
def arrow(p, q, c="0.4", lw=1.8, ms=16):
    cv.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, shrinkA=0, shrinkB=0, zorder=3))

rng = np.random.default_rng(5)
def eeg(x0, x1, y, amp, spike=False, c="0.15"):
    x = np.linspace(x0, x1, 260); s = np.convolve(rng.standard_normal(260), np.ones(4) / 4, "same") * amp + 0.25 * amp * np.sin(np.linspace(0, 30, 260))
    if spike: s += 2.6 * np.exp(-((x - (x0 + 0.48 * (x1 - x0))) / 0.35) ** 2) * np.sign(rng.standard_normal())
    cv.plot(x, y + s, c=c, lw=1.0, zorder=4)
def cylinder(x, y, w, h, col, lab=None):
    fc, ec = mix(col, 0.65), mix(col, 0.0)
    cv.add_patch(Ellipse((x, y - h / 2), w, h * 0.38, fc=fc, ec=ec, lw=1.6, zorder=4))
    cv.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec="none", zorder=5))
    cv.plot([x - w / 2, x - w / 2], [y - h / 2, y + h / 2], c=ec, lw=1.6, zorder=6); cv.plot([x + w / 2, x + w / 2], [y - h / 2, y + h / 2], c=ec, lw=1.6, zorder=6)
    cv.add_patch(Arc((x, y), w, h * 0.38, theta1=180, theta2=360, color=ec, lw=1.3, zorder=6))
    cv.add_patch(Ellipse((x, y + h / 2), w, h * 0.38, fc=mix(col, 0.82), ec=ec, lw=1.6, zorder=6))
    if lab: cv.text(x, y - h / 2 - 1.5, lab, ha="center", va="center", fontsize=9, color="0.25", zorder=6)
def padlock(x, y, s, col, lab=None):
    cv.add_patch(Arc((x, y + 0.9 * s), 1.5 * s, 2.2 * s, theta1=0, theta2=180, color="0.2", lw=2.2, zorder=5))
    cv.plot([x - 0.75 * s, x - 0.75 * s], [y + 0.4 * s, y + 0.9 * s], c="0.2", lw=2.2, zorder=5); cv.plot([x + 0.75 * s, x + 0.75 * s], [y + 0.4 * s, y + 0.9 * s], c="0.2", lw=2.2, zorder=5)
    box(x - 1.25 * s, y - 1.2 * s, x + 1.25 * s, y + 0.5 * s, mix(col, 0.55), "0.2", 1.8, 0.35 * s, 6)
    cv.add_patch(Circle((x, y - 0.25 * s), 0.22 * s, fc="0.2", zorder=7)); cv.plot([x, x], [y - 0.3 * s, y - 0.75 * s], c="0.2", lw=2, zorder=7)
    if lab: cv.text(x, y - 1.2 * s - 1.7, lab, ha="center", va="center", fontsize=9.5, weight="bold", linespacing=1.05, zorder=7)
def download(x, y, s, col, lab):
    cv.plot([x, x], [y + 1.4 * s, y - 0.1 * s], c=col, lw=3.2, zorder=5, solid_capstyle="butt")
    cv.add_patch(plt.Polygon([[x - 0.65 * s, y + 0.05 * s], [x + 0.65 * s, y + 0.05 * s], [x, y - 0.75 * s]], fc=col, ec="none", zorder=6))
    cv.plot([x - 1.3 * s, x - 1.3 * s, x + 1.3 * s, x + 1.3 * s], [y - 0.2 * s, y - 1.1 * s, y - 1.1 * s, y - 0.2 * s], c="0.2", lw=2.2, zorder=5)
    cv.text(x, y - 1.2 * s - 1.7, lab, ha="center", va="center", fontsize=9.5, weight="bold", linespacing=1.05, zorder=7)
def check(x, y, s, col, lab):
    cv.add_patch(Circle((x, y), 1.35 * s, fc=mix(col, 0.55), ec="0.2", lw=1.8, zorder=5))
    cv.plot([x - 0.6 * s, x - 0.15 * s, x + 0.7 * s], [y, y - 0.5 * s, y + 0.55 * s], c="0.15", lw=2.6, zorder=6, solid_capstyle="round")
    cv.text(x, y - 1.2 * s - 1.7, lab, ha="center", va="center", fontsize=9.5, weight="bold", linespacing=1.05, zorder=7)
def magnifier(x, y, r, col):
    cv.add_patch(Circle((x, y), r, fc="white", ec="0.2", lw=2.4, zorder=5))
    for k, hh in enumerate((0.5, 0.9, 1.35)):
        cv.add_patch(Rectangle((x - 0.95 * r / 1.6 + k * 0.62 * r / 1.6 * 1.25, y - 0.75 * r / 1.6), 0.45 * r / 1.6 * 1.25, hh * r / 1.6, fc=mix(col, 0.35), ec=col, lw=1, zorder=6))
    th = np.deg2rad(-45); cv.plot([x + r * np.cos(th), x + 1.9 * r * np.cos(th)], [y + r * np.sin(th), y + 1.9 * r * np.sin(th)], c=col, lw=6, solid_capstyle="round", zorder=5)

C = ["#64748b", "#2a9d8f", "#2f6fbf", "#d9480f", "#7c4dbd"]
CARD = {1: (80.5, 93.5), 2: (64.5, 77.5), 3: (48.5, 61.5), 4: (28.0, 45.5), 5: (12.0, 25.0)}
X0, X1 = 3, 73
cv.text(W / 2, 97, "Figure 2. Study workflow", ha="center", va="center", fontsize=24, weight="bold")
def card(n, title, sub, lines, emph=False):
    y0, y1 = CARD[n]; c = C[n - 1]
    box(X0, y0, X1, y1, mix(c, 0.9 if emph else 0.92), c if emph else mix(c, 0.55), 2.6 if emph else 1.3)
    cy = y1 - 4.0
    cv.add_patch(Circle((8, cy), 2.6, fc=c, ec="none", zorder=3)); cv.text(8, cy, str(n), ha="center", va="center", fontsize=17, weight="bold", color="white", zorder=4)
    cv.plot([12.2, 12.2], [y0 + 8 if emph else y0 + 3.2, y1 - 1.6], c=mix(c, 0.6), lw=1)
    cv.text(13.5, y1 - 2.9, title, fontsize=16, weight="bold", va="center")
    cv.text(13.5, y1 - 5.4, sub, fontsize=11, style="italic", color="0.4", va="center")
    for k, s in enumerate(lines): cv.text(13.5, y1 - 8.4 - k * 2.3, "•  " + s, fontsize=10.2, va="center")
for n in range(1, 5): arrow((W / 2 - 2, CARD[n][0]), (W / 2 - 2, CARD[n + 1][1]))

card(1, "Preprocessing", "one pipeline, rules fixed in advance",
     ["Resample 250 Hz · mains notch · robust reference", "Bad-channel interpolation · ICA eye removal · autoreject"])
for k in range(3): eeg(53.5, 61.5, 90 - k * 2.6, 0.32, spike=True)
arrow((62.3, 87.4), (64.6, 87.4), "0.3", 2.2, 14)
for k in range(3): eeg(65.3, 72, 90 - k * 2.6, 0.12)

card(2, "Model development", "development datasets only",
     ["Robot speech (N = 12) · Thinking out loud (N = 10)", "Design chosen by a pre-written selection rule"])
cylinder(55.5, 72.0, 4.2, 3.6, C[1], "Robot"); cylinder(61.5, 72.0, 4.2, 3.6, C[1], "TOL")
arrow((64.4, 72.0), (66.3, 72.0), "0.3", 2.2, 14); padlock(69.3, 72.3, 1.25, C[1], "Design\nfrozen")

card(3, "External check (exploratory)", "frozen model on unseen datasets",
     ["Aguilera (N = 15) · FEIS (N = 2) · KaraOne (N = 14)", "Compared with Riemannian and deep-learning baselines"])
for k, lab in enumerate(("Aguilera", "FEIS", "KaraOne")): cylinder(56.5 + k * 6.3, 56.0, 4.4, 3.8, C[2], lab)

card(4, "Pre-registered confirmation", "new dataset: BCI Competition 2020 Track 3 (N = 15, 5 phrases)",
     ["Organisers' train / test split", "Eye + muscle regression · sham control · 1000 permutations"], emph=True)
padlock(56.0, 38.6, 1.3, C[3], "Plan\nlocked"); arrow((58.4, 38.3), (60.2, 38.3), "0.3", 1.8, 12)
download(62.8, 38.6, 1.3, C[3], "Data\nverified"); arrow((65.2, 38.3), (66.9, 38.3), "0.3", 1.8, 12)
check(69.3, 38.6, 1.3, C[3], "Analysis\nrun once")
box(13.5, 29.2, 71.0, 32.8, mix(C[3], 0.85), C[3], 1.4, 1.9, 3)
cv.text((13.5 + 71) / 2, 31.0, "H1 confirmed: above chance after eye + muscle control (p = 0.001)", ha="center", va="center", fontsize=11, weight="bold", color=C[3], zorder=4)

card(5, "Diagnosis and improvement test", "after confirmation",
     ["Overfitting · data limits · feature contributions", "3 modifications × 6 datasets → none adopted"])
magnifier(62.5, 19.6, 3.0, C[4])

bx = 75.2; cv.plot([bx - 1.0, bx, bx, bx - 1.0], [CARD[2][1] - 1, CARD[2][1] - 1, CARD[5][0] + 1, CARD[5][0] + 1], c="0.45", lw=1.3)
cv.text(bx + 1.6, (CARD[2][1] + CARD[5][0]) / 2, "same frozen code, hash-checked at every stage", rotation=90, ha="center", va="center", fontsize=10.5, color="0.4")
arrow((W / 2 - 2, CARD[5][0]), (W / 2 - 2, 8.5))
box(W / 2 - 15, 2.2, W / 2 + 11, 8.5, mix(C[3], 0.88), C[3], 1.8, 1.8)
cv.text(W / 2 - 2, 5.35, "Final model: CORE", ha="center", va="center", fontsize=17, weight="bold")

for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
    p = os.path.join(OUT, "fig2_workflow." + ext); fig.savefig(p, facecolor="white", **kw); print("saved", p)
