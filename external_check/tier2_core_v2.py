"""EXPLORATORY: frozen CORE v2 (core_v2_freeze.txt) on Tier 2 with the plan v3 analysis (same trials, same primary folds,
same 1000 within-fold label permutations, same real and sham virtual-EOG regression, same statistics stats_v3.py).
Labelled exploratory because Tier 2 results were seen before CORE v2 was chosen. Competitor scores are copied unchanged."""
import os, re, sys, json, time, glob, shutil, hashlib, warnings
import numpy as np, pandas as pd, mne, pywt
from scipy.signal.windows import dpss
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from pyriemann.tangentspace import TangentSpace
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
B = os.environ.get("DEV_DIR", r"G:\PROJECTS\EEG speech"); T2 = os.environ.get("T2_DIR", os.path.join(B, "tier2"))
TEST = os.environ.get("DEV_TEST") == "1"
FREEZE_SHA = "016d95e3fb2cc238830e28e7687f4e561416eecb170a56f58f3d001d81a2bc51"
N_PERM, SEED, SF = (5 if TEST else 1000), 42, 250.0
PREP, RES, OUT = os.path.join(T2, "prep"), os.path.join(T2, "results"), os.path.join(T2, "results_core_v2")
os.makedirs(OUT, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

# ---- 1. frozen code: verify freeze record and dev_v2.py, then use dev_v2's own functions (no copy) ----
fr = os.path.join(B, "core_v2_freeze.txt")
if not TEST and sha(fr) != FREEZE_SHA: raise SystemExit("STOP: core_v2_freeze.txt changed")
want = re.search(r"([0-9a-f]{64})  dev_v2\.py", open(fr, encoding="utf-8").read()).group(1)
src_p = os.path.join(B, "dev_v2.py")
if sha(src_p) != want: raise SystemExit("STOP: dev_v2.py differs from the frozen version")
src = open(src_p, encoding="utf-8-sig").read()
a, b = src.index("BANDS = {"), src.index("VARIANTS = list(")
NS = dict(np=np, mne=mne, pywt=pywt, dpss=dpss, LDA=LDA, LogisticRegression=LogisticRegression,
          StratifiedKFold=StratifiedKFold, TangentSpace=TangentSpace, time=time, os=os, OUT=OUT)
exec(src[a:b], NS)
features, building_matrices, predict, CORE = NS["features"], NS["building_matrices"], NS["predict"], NS["CORE"]

def log(s):
    print(s, flush=True)
    with open(os.path.join(OUT, "core_v2_tier2_log.txt"), "a", encoding="utf-8") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + s + "\n")

# ---- 2. per participant ----
def run(u, s):
    t0 = time.time()
    r = np.load(os.path.join(RES, "%s_s%02d.npz" % (u, s)), allow_pickle=True)
    info = json.load(open(os.path.join(PREP, "%s_s%02d_prep.json" % (u, s))))
    ep = mne.read_epochs(os.path.join(PREP, "%s_s%02d_clean-epo.fif" % (u, s)), preload=True)
    ep.crop(0.0, info["win"], include_tmax=False); meta = ep.metadata.reset_index(drop=True)
    trial = meta["trial"].values.astype(int)
    if not np.array_equal(trial, r["trial"]): raise RuntimeError("trial list differs from the plan v3 result file")
    sel, g = r["primary__sel"], r["primary__folds"]; y = r["y"][sel]; X = ep.get_data()[sel] * 1e6
    CONF = np.load(os.path.join(PREP, "%s_s%02d_eog.npz" % (u, s)))["v22"][trial][sel]
    classes = np.arange(1, len(r["labels"]) + 1); groups = sorted(set(g)); F = features(X, SF)
    prep = []
    for k in groups:                                            # same sham construction as plan v3 analyse_generic
        tr_, te_ = g != k, g == k
        srng = np.random.default_rng(SEED + 1000 * int(k)); Cs = CONF.copy()
        for kk in groups:
            ix = np.where(g == kk)[0]; Cs[ix] = CONF[srng.permutation(ix)]
        M = {"noCR": building_matrices(F, tr_, te_, CONF, False), "CR": building_matrices(F, tr_, te_, CONF, True),
             "sham": building_matrices(F, tr_, te_, Cs, True)}
        prep.append((tr_, te_, M))
    def score(yv, clf):
        o = {}
        for tr_, te_, M in prep:
            for t_, MM in M.items():
                o.setdefault(t_, []).append(bacc(yv[te_], predict(MM, yv[tr_], classes, CORE, clf, "EQ", 0)))
        return o
    v1 = score(y, "NM")                                         # reproduction of plan v3 CORE (v1)
    d = max(np.max(np.abs(np.array(v1[t_]) - r["primary__CORE_%s__obs" % t_])) for t_ in ("noCR", "CR", "sham"))
    if d > 1e-9: raise RuntimeError("CORE v1 not reproduced (max |diff| %.3g) - stop" % d)
    obs = score(y, "sLDA"); rng = np.random.default_rng(SEED); null = {t_: [] for t_ in obs}
    for it in range(N_PERM):                                    # identical permutation sequence to plan v3
        yp = y.copy()
        for k in groups:
            ix = np.where(g == k)[0]; yp[ix] = y[rng.permutation(ix)]
        o = score(yp, "sLDA")
        for t_ in null: null[t_].append(np.mean(o[t_]))
        if (it + 1) % 250 == 0: print("    %s S%02d permutations %d/%d [%.1f min]" % (u, s, it + 1, N_PERM, (time.time() - t0) / 60), flush=True)
    KEEP = ("labels", "y", "trial", "corr_h", "corr_v", "primary__sel", "primary__folds", "primary__MDM__obs", "primary__LR_cov__obs",
            "primary__vEOG22__obs", "primary__vEOG22__null", "primary__rEOG22__obs", "primary__rEOG22__null")
    save = {k: r[k] for k in r.files if k in KEEP}           # competitors and EOG controls only; v1 building scores not carried over
    for t_ in obs:
        save["primary__CORE_%s__obs" % t_] = np.array(obs[t_]); save["primary__CORE_%s__null" % t_] = np.array(null[t_])
        save["primary__COREv1_%s__obs" % t_] = r["primary__CORE_%s__obs" % t_]
    np.savez(os.path.join(OUT, "%s_s%02d.npz" % (u, s)), **save)
    dp = os.path.join(RES, "%s_s%02d_deep.npz" % (u, s))
    if os.path.exists(dp): shutil.copyfile(dp, os.path.join(OUT, "%s_s%02d_deep.npz" % (u, s)))
    pv = lambda t_: (1 + np.sum(np.array(null[t_]) >= np.mean(obs[t_]))) / (1 + N_PERM)
    log("%s S%02d | v1 reproduced (max |diff| %.1e) | CORE v1 %.3f / after reg %.3f | CORE v2 %.3f (p %.4f) / after reg %.3f (p %.4f) / sham %.3f [%.1f min]"
        % (u, s, d, np.mean(v1["noCR"]), np.mean(v1["CR"]), np.mean(obs["noCR"]), pv("noCR"), np.mean(obs["CR"]), pv("CR"),
           np.mean(obs["sham"]), (time.time() - t0) / 60))

log("CORE v2 Tier 2 EXPLORATORY start (freeze %s, dev_v2 %s)" % (FREEZE_SHA[:16], want[:16]))
for f in sorted(glob.glob(os.path.join(RES, "*_s[0-9][0-9].npz"))):
    u, s = os.path.basename(f)[:-8], int(f[-6:-4])
    if os.path.exists(os.path.join(OUT, os.path.basename(f))): continue
    run(u, s)

# ---- 3. plan v3 statistics, unchanged code, pointed at the CORE v2 results folder ----
st = open(os.path.join(T2, "stats_v3.py"), encoding="utf-8-sig").read()
i_res = st.index('RES = os.path.join(T2, "results")'); i_end = st.index('report("contig__"')
st = st[:i_end].replace('RES = os.path.join(T2, "results")', 'RES = os.path.join(T2, "results_core_v2")', 1)
print("\n" + "#" * 110 + "\nEXPLORATORY - CORE v2 on Tier 2, plan v3 statistics (Tier 2 was seen before CORE v2 was chosen)\n" + "#" * 110)
os.environ["T2_DIR"] = T2
exec(compile(st, "stats_v3.py (results_core_v2)", "exec"), {"__name__": "__main__"})

# ---- 4. descriptive: CORE v2 minus CORE v1, per unit (Aguilera = mean of traditional and gamified) ----
rows = []
for f in sorted(glob.glob(os.path.join(OUT, "*_s[0-9][0-9].npz"))):
    z = np.load(f, allow_pickle=True); u = os.path.basename(f)[:-8]
    rows.append(dict(unit={"trad": "Aguilera", "gam": "Aguilera", "feis": "FEIS", "kara": "KaraOne"}[u], s=int(f[-6:-4]),
                     **{"%s_%s" % (m, t_): z["primary__%s_%s__obs" % (k, t_)].mean() for m, k in (("v2", "CORE"), ("v1", "COREv1")) for t_ in ("noCR", "CR")}))
D = pd.DataFrame(rows).groupby(["unit", "s"]).mean().reset_index()
for t_ in ("noCR", "CR"): D["gain_" + t_] = D["v2_" + t_] - D["v1_" + t_]
print("\nDESCRIPTIVE: CORE v2 minus CORE v1 (mean gain; participants with gain > 0)")
for un, d in D.groupby("unit"):
    print("   %-9s N %2d | without regression %+.4f (%d/%d) | after regression %+.4f (%d/%d)" % (un, len(d), d.gain_noCR.mean(),
          (d.gain_noCR > 0).sum(), len(d), d.gain_CR.mean(), (d.gain_CR > 0).sum(), len(d)))
D.to_csv(os.path.join(OUT, "core_v2_vs_v1.csv"), index=False)
