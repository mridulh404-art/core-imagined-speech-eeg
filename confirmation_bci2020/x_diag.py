"""EXPLORATORY X2 - WHY IS CORE v2 BEHIND? Diagnostics on plan v4 data (BCI2020 Track 3, cleaned epochs, organisers' split:
train run-00, test runs 01+02). Everything is scored AFTER eye+muscle regression ('CR', plan v4 5.3) unless marked noCR.
Uses the frozen CORE code (dev_v2.py, hash-checked). From this point BCI2020 counts as DEVELOPMENT data (plan v4 is finished).
D1 each building alone             D2 leave-one-building-out (does a building help or dilute?)   D3 add a building CORE lacks
D4 equal vote vs best possible subset of buildings (upper bound: chosen on the test set, so optimistic by construction)
D5 learning curve (25/50/75/100% of training trials)   D6 time window (where in the 3.1 s is the information?)
D7 confusion matrix (which phrases are mixed up)        D8 training vs test accuracy (overfitting)"""
import os, time, hashlib, itertools, warnings, numpy as np, pandas as pd, mne, pywt
from scipy.signal.windows import dpss
from sklearn.metrics import balanced_accuracy_score as bacc, confusion_matrix
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from pyriemann.tangentspace import TangentSpace
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
TEST = os.environ.get("V4_TEST") == "1"
ROOT = os.environ.get("DEV_DIR", r"G:\PROJECTS\EEG speech"); B = os.environ.get("V4_DIR", os.path.join(ROOT, "plan_v4"))
RES, OUT = os.path.join(B, "results"), os.path.join(B, "exploratory_X2_diagnosis"); os.makedirs(OUT, exist_ok=True)
src_p = os.path.join(ROOT, "dev_v2.py")
if not TEST and hashlib.sha256(open(src_p, "rb").read()).hexdigest() != "96717ff748daa4c8982bcd1c2d3b9741f93d8cd4009eb1c9b0c8f65fa51aba67":
    raise SystemExit("STOP: dev_v2.py differs from the frozen version")
src = open(src_p, encoding="utf-8-sig").read()
NS = dict(np=np, mne=mne, pywt=pywt, dpss=dpss, LDA=LDA, LogisticRegression=LogisticRegression, StratifiedKFold=StratifiedKFold,
          TangentSpace=TangentSpace, time=time, os=os, OUT=OUT)
exec(src[src.index("BANDS = {"):src.index("VARIANTS = list(")], NS)
features, temporal, building_matrices, lda_logp, CORE = NS["features"], NS["temporal"], NS["building_matrices"], NS["lda_logp"], NS["CORE"]
LABELS = ["Hello", "Help me", "Stop", "Thank you", "Yes"]; classes = np.arange(1, 6); SF = 250.0; CH = 0.2
EMG_CH = ["FT9", "FT10", "T7", "T8", "TP9", "TP10"]
def vemg12(E, chs):
    T = E.shape[-1]; tap = dpss(T, 2.0, 3); fr = np.fft.rfftfreq(T, 1 / SF); X = E[:, [chs.index(c) for c in EMG_CH]]
    S = (np.abs(np.fft.rfft(X[:, None] * tap[None, :, None, :], axis=-1)) ** 2).mean(axis=1)
    return np.concatenate([np.log(S[:, :, (fr >= lo) & (fr < hi)].mean(axis=2)) for lo, hi in ((30, 45), (55, 100))], axis=1)
def vote(LP, blds): return classes[np.mean([np.exp(LP[g]) for g in blds], 0).argmax(1)]
def logps(F, tr, te, CONF, cr, y, blds):
    M = building_matrices({g: F[g] for g in blds}, tr, te, CONF, cr)
    return {g: lda_logp(M[g][0], y[tr], M[g][1], classes) for g in blds}

rows, conf_sum, t0 = [], np.zeros((5, 5)), time.time()
SUBJ = [1, 2] if TEST else range(1, 16)
for s in SUBJ:
    if not os.path.exists(os.path.join(RES, "s%02d_res.npz" % s)): continue
    ep = mne.read_epochs(os.path.join(RES, "s%02d_clean-epo.fif" % s), preload=True)
    meta = ep.metadata.reset_index(drop=True); trial = meta["trial"].values.astype(int)
    y = np.array([LABELS.index(l) + 1 for l in meta["label"]]); Xv = ep.get_data(); X = Xv * 1e6
    CONF = np.c_[np.load(os.path.join(RES, "s%02d_eog.npz" % s))["v22"][trial], vemg12(Xv, ep.ch_names)]
    tr, te = meta["run"].values == 0, meta["run"].values > 0
    F = features(X, SF); F["temporal"] = temporal(X, SF)
    ALLB = CORE + ["slow", "lowgamma", "highgamma", "temporal"]
    LP = logps(F, tr, te, CONF, True, y, ALLB); LPn = logps(F, tr, te, CONF, False, y, CORE)
    r = dict(S=s, CORE_noCR=bacc(y[te], vote(LPn, CORE)), CORE_CR=bacc(y[te], vote(LP, CORE)))
    for g in ALLB: r["D1_alone_" + g] = bacc(y[te], classes[LP[g].argmax(1)])                      # D1
    for g in CORE: r["D2_without_" + g] = bacc(y[te], vote(LP, [b for b in CORE if b != g]))     # D2
    for g in ("slow", "lowgamma", "highgamma", "temporal"): r["D3_plus_" + g] = bacc(y[te], vote(LP, CORE + [g]))   # D3
    best = max(((bacc(y[te], vote(LP, list(c))), c) for k in range(1, 8) for c in itertools.combinations(CORE, k)), key=lambda t: t[0])
    r["D4_best_subset"] = best[0]; r["D4_best_subset_buildings"] = "+".join(best[1])                 # D4
    rng = np.random.default_rng(42); itr = np.where(tr)[0]                                           # D5
    for frac in (0.25, 0.5, 0.75):
        a = []
        for rep in range(5):
            sub = np.concatenate([rng.choice(itr[y[itr] == c], max(3, int(round(frac * (y[itr] == c).sum()))), replace=False) for c in classes])
            m = np.zeros(len(y), bool); m[sub] = True; a.append(bacc(y[te], vote(logps(F, m, te, CONF, True, y, CORE), CORE)))
        r["D5_train_%d%%" % int(frac * 100)] = np.mean(a)
    r["D5_train_100%"] = r["CORE_CR"]
    T = X.shape[-1]                                                                                    # D6
    for lab, a, b in (("0.0-1.0s", 0, 250), ("1.0-2.0s", 250, 500), ("2.0-3.1s", 500, T), ("0.0-2.0s", 0, 500), ("1.0-3.1s", 250, T)):
        Fw = features(X[..., a:b], SF); r["D6_window_" + lab] = bacc(y[te], vote(logps(Fw, tr, te, CONF, True, y, CORE), CORE))
    pred = vote(LP, CORE); conf_sum += confusion_matrix(y[te], pred, labels=classes, normalize="true")   # D7
    Mtr = building_matrices({g: F[g] for g in CORE}, tr, tr, CONF, True)
    LPtr = {g: lda_logp(Mtr[g][0], y[tr], Mtr[g][1], classes) for g in CORE}                          # predict own training trials
    r["D8_train_acc"] = bacc(y[tr], vote(LPtr, CORE)); r["D8_test_acc"] = r["CORE_CR"]                # D8
    rows.append(r); print("S%02d done: CORE after reg %.3f | best single building %s | best subset %.3f (%s) [%.1f min]"
                          % (s, r["CORE_CR"], max(ALLB, key=lambda g: r["D1_alone_" + g]), best[0], r["D4_best_subset_buildings"], (time.time() - t0) / 60), flush=True)

R = pd.DataFrame(rows).set_index("S"); N = len(R); R.to_csv(os.path.join(OUT, "X2_per_participant.csv"))
pd.set_option("display.width", 220)
def signflip(d):
    d = np.asarray(d, float); idx = np.arange(2 ** len(d), dtype=np.int64); S = 1 - 2 * ((idx[:, None] >> np.arange(len(d))) & 1)
    m = (S * d).mean(1); return float(min(1, 2 * min(np.mean(m >= d.mean() - 1e-12), np.mean(m <= d.mean() + 1e-12))))
def table(cols, ref="CORE_CR"):
    return pd.DataFrame([dict(item=c.split("_", 1)[1] if c.startswith("D") else c, mean=R[c].mean(), minus_CORE=(R[c] - R[ref]).mean(),
                              better_than_CORE="%d/%d" % (((R[c] - R[ref]) > 1e-12).sum(), N), p_two_sided=signflip((R[c] - R[ref]).values),
                              above_chance="%d/%d" % ((R[c] > CH).sum(), N)) for c in cols])
H = lambda t: print("\n" + "=" * 110 + "\n" + t + "\n" + "=" * 110)
print("\nCORE v2: without regression %.3f | after eye+muscle regression %.3f (N = %d, chance 0.20). All p values uncorrected, exploratory."
      % (R.CORE_noCR.mean(), R.CORE_CR.mean(), N))
H("D1 each building ALONE (after regression) - which members of the society carry information?")
print(table([c for c in R if c.startswith("D1_")]).sort_values("mean", ascending=False).to_string(index=False, float_format=lambda v: "%.3f" % v))
H("D2 CORE WITHOUT one building - positive 'minus_CORE' means the society is better without it (that building dilutes the vote)")
print(table([c for c in R if c.startswith("D2_")]).to_string(index=False, float_format=lambda v: "%.3f" % v))
H("D3 CORE PLUS a building it does not have (slow 1-4 Hz, low/high gamma, temporal waveform)")
print(table([c for c in R if c.startswith("D3_")]).to_string(index=False, float_format=lambda v: "%.3f" % v))
H("D4 equal vote vs BEST POSSIBLE subset per participant (upper bound, optimistic by construction)")
print("equal vote %.3f | best subset %.3f | gap %.3f" % (R.CORE_CR.mean(), R.D4_best_subset.mean(), (R.D4_best_subset - R.CORE_CR).mean()))
print("buildings in best subsets (how often):", pd.Series("+".join(R.D4_best_subset_buildings).split("+")).value_counts().to_dict())
H("D5 LEARNING CURVE - still rising at 100% means CORE is short of data")
print(table(["D5_train_25%", "D5_train_50%", "D5_train_75%", "D5_train_100%"]).to_string(index=False, float_format=lambda v: "%.3f" % v))
H("D6 TIME WINDOW - where in the trial is the information? (full window = CORE_CR)")
print(table([c for c in R if c.startswith("D6_")]).to_string(index=False, float_format=lambda v: "%.3f" % v))
H("D7 CONFUSION (rows = true phrase, columns = predicted; mean over participants, after regression)")
print(pd.DataFrame(conf_sum / N, index=LABELS, columns=LABELS).to_string(float_format=lambda v: "%.2f" % v))
H("D8 OVERFITTING - training accuracy vs test accuracy")
print("training %.3f | test %.3f | gap %.3f" % (R.D8_train_acc.mean(), R.D8_test_acc.mean(), (R.D8_train_acc - R.D8_test_acc).mean()))
print("\nSaved: %s" % os.path.join(OUT, "X2_per_participant.csv"))
