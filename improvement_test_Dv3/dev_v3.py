"""DEVELOPMENT D-v3 (protocol dev_protocol_D-v3.txt, sha256 checked): 8 variants of CORE = CORE v2 x three fixes targeting
weaknesses measured in X2.  PCA: per-building PCA on training rows, k = min(p, floor(n_train/10)) (overfitting)
WV: weighted vote, weight = max(0, inner-CV balanced accuracy - chance) of each building (dilution)
XS: cross-participant training within a dataset after Euclidean alignment (He & Wu 2020) (too little data).
Pool: robot, Thinking out loud, Aguilera, FEIS, KaraOne, BCI2020. Score: balanced accuracy after fold-wise regression on
vEOG22 + vEMG2 (all-channel log power 30-45 and 55-100 Hz), minus chance. Frozen CORE code from dev_v2.py (hash-checked)."""
import os, json, time, glob, hashlib, itertools, warnings, numpy as np, pandas as pd, mne, pywt
from scipy.signal.windows import dpss
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from pyriemann.tangentspace import TangentSpace
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
TEST = os.environ.get("DEV_TEST") == "1"
B = os.environ.get("DEV_DIR", r"G:\PROJECTS\EEG speech")
PROTO = os.path.join(B, "dev_protocol_D-v3.txt"); PROTO_SHA = os.environ.get("D3_SHA", "")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if not TEST:
    if sha(os.path.join(B, "dev_v2.py")) != "96717ff748daa4c8982bcd1c2d3b9741f93d8cd4009eb1c9b0c8f65fa51aba67": raise SystemExit("STOP: dev_v2.py changed")
    if not PROTO_SHA or sha(PROTO) != PROTO_SHA: raise SystemExit("STOP: set D3_SHA to the protocol sha256 (protocol missing or changed)")
OUT = os.path.join(B, "dev_v3_results"); os.makedirs(OUT, exist_ok=True)
src = open(os.path.join(B, "dev_v2.py"), encoding="utf-8-sig").read()
NS = dict(np=np, mne=mne, pywt=pywt, dpss=dpss, LDA=LDA, LogisticRegression=LogisticRegression, StratifiedKFold=StratifiedKFold,
          TangentSpace=TangentSpace, time=time, os=os, OUT=OUT)
exec(src[src.index("BANDS = {"):src.index("VARIANTS = list(")], NS)
features, building_matrices, lda_logp, CORE = NS["features"], NS["building_matrices"], NS["lda_logp"], NS["CORE"]
SF = 250.0
VARIANTS = list(itertools.product((0, 1), (0, 1), (0, 1)))                       # (PCA, WV, XS)
vname = lambda v: "CORE v2" if v == (0, 0, 0) else "+".join(n for n, f in zip(("PCA", "WV", "XS"), v) if f)

def log(s):
    print(s, flush=True)
    with open(os.path.join(OUT, "dev_v3_log.txt"), "a", encoding="utf-8") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + s + "\n")

def vemg2(Xv):
    T = Xv.shape[-1]; tap = dpss(T, 2.0, 3); fr = np.fft.rfftfreq(T, 1 / SF)
    S = (np.abs(np.fft.rfft(Xv[:, None] * tap[None, :, None, :], axis=-1)) ** 2).mean(axis=1).mean(axis=1)   # trials x freqs, all-channel mean
    return np.stack([np.log(np.maximum(S[:, (fr >= lo) & (fr < hi)].mean(axis=1), 1e-30)) for lo, hi in ((30, 45), (55, 100))], axis=1)

def ea(X):
    R = np.mean([x @ x.T / x.shape[-1] for x in X], axis=0); w, V = np.linalg.eigh(R)
    return np.einsum("ij,njt->nit", (V / np.sqrt(np.maximum(w, w.max() * 1e-12))) @ V.T, X)

# ---------------- loaders: one unit = one participant recording ----------------
def U(ds, uid, X, y, grp, tgroups, eog, chance, part=None, ref=None, pool=None):
    """Memory: the raw epochs are turned into CORE features (own + Euclidean-aligned) and confounds right away and then dropped,
    so only one participant's raw data is in memory at a time. Same float64 arithmetic as before - results unchanged."""
    Xu = X * 1e6; C = np.c_[eog, vemg2(X)]
    Fown = {g: v for g, v in features(Xu, SF).items() if g in CORE}
    Fx = {g: v for g, v in features(ea(Xu), SF).items() if g in CORE}
    del Xu
    return dict(ds=ds, uid=uid, shape=X.shape[1:], Fown=Fown, Fx=Fx, C=C, y=np.asarray(y).astype(int), grp=np.asarray(grp), tg=list(tgroups),
                chance=chance, part=part or uid, ref=ref, pool=pool or ds)
def load_robot():
    out = []; dv = pd.read_csv(os.path.join(B, "dev_v2_results", "dev_v2_per_participant.csv")) if os.path.exists(os.path.join(B, "dev_v2_results", "dev_v2_per_participant.csv")) else None
    for p in ([4, 12] if TEST else range(4, 16)):
        P = os.path.join(B, "robot_speech", "prep", "p%02d_%s"); d = os.path.exists(P % (p, "cleanD-epo.fif"))
        if not os.path.exists(P % (p, "cleanD.json" if d else "clean.json")) or json.load(open(P % (p, "cleanD.json" if d else "clean.json"))).get("excluded"): continue
        ep = mne.read_epochs(P % (p, "cleanD-epo.fif" if d else "clean-epo.fif"), preload=True); ep.crop(0.0, 1.98, include_tmax=False)
        m = ep.metadata.reset_index(drop=True); sel = np.where(m["mode"].values == "silent")[0]
        eog = np.load(P % (p, "vEOG_D.npz"), allow_pickle=True)["v22"][m["trial"].values[sel].astype(int)]; blk = m["block"].values[sel]
        ref = None if dv is None else float(dv[(dv.dataset == "robot") & (dv.P == p)]["sLDA+EQ|noCR"].iloc[0])
        out.append(U("Robot", "P%02d" % p, ep.get_data()[sel], m["word"].values[sel], blk, sorted(set(blk)), eog, 0.20, ref=ref))
    return out
def load_tol():
    out = []; dv = pd.read_csv(os.path.join(B, "dev_v2_results", "dev_v2_per_participant.csv")) if os.path.exists(os.path.join(B, "dev_v2_results", "dev_v2_per_participant.csv")) else None
    for s in ([1] if TEST else range(1, 11)):
        P = os.path.join(B, "thinking_out_loud", "prep", "p%02d_%s"); info = json.load(open(P % (s, "cleanC_V1.json")))
        if not info["inner"]["included"]: continue
        ep = mne.read_epochs(P % (s, "cleanC_V1-epo.fif"), preload=True); ep.crop(0.0, 2.5, include_tmax=False)
        m = ep.metadata.reset_index(drop=True); us = info["inner"]["usable_sessions"]
        sel = np.where((m["cond"].values == "inner") & m["session"].isin(us).values)[0]
        eog = np.load(P % (s, "vEOG_D.npz"), allow_pickle=True)["v22"][m["gid"].values[sel].astype(int)]
        ref = None if dv is None or not ((dv.dataset == "TOL") & (dv.P == s)).any() else float(dv[(dv.dataset == "TOL") & (dv.P == s)]["sLDA+EQ|noCR"].iloc[0])
        out.append(U("Thinking out loud", "P%02d" % s, ep.get_data()[sel], m["word"].values[sel], m["session"].values[sel], us, eog, 0.25, ref=ref))
    return out
def load_tier2(u, ds, chance):
    out = []; T2 = os.path.join(B, "tier2")
    for f in sorted(glob.glob(os.path.join(T2, "results", "%s_s[0-9][0-9].npz" % u))):
        s = int(f[-6:-4]); r = np.load(f, allow_pickle=True); info = json.load(open(os.path.join(T2, "prep", "%s_s%02d_prep.json" % (u, s))))
        ep = mne.read_epochs(os.path.join(T2, "prep", "%s_s%02d_clean-epo.fif" % (u, s)), preload=True); ep.crop(0.0, info["win"], include_tmax=False)
        tr = ep.metadata["trial"].values.astype(int)
        if not np.array_equal(tr, r["trial"]): raise SystemExit("STOP: %s S%02d trial list differs" % (u, s))
        sel, g = r["primary__sel"], r["primary__folds"]
        eog = np.load(os.path.join(T2, "prep", "%s_s%02d_eog.npz" % (u, s)))["v22"][tr][sel]
        rc = os.path.join(T2, "results_core_v2", "%s_s%02d.npz" % (u, s))
        ref = float(np.load(rc)["primary__CORE_noCR__obs"].mean()) if os.path.exists(rc) else None
        out.append(U(ds, "%s S%02d" % (u, s), ep.get_data()[sel], r["y"][sel], g, sorted(set(g)), eog, chance, part="S%02d" % s, ref=ref, pool=u))
        out[-1]["labels"] = tuple(r["labels"])
    return out
def load_bci():
    out = []; R4 = os.path.join(B, "plan_v4", "results")
    for s in ([1, 2] if TEST else range(1, 16)):
        if not os.path.exists(os.path.join(R4, "s%02d_res.npz" % s)): continue
        ep = mne.read_epochs(os.path.join(R4, "s%02d_clean-epo.fif" % s), preload=True); m = ep.metadata.reset_index(drop=True)
        L = ["Hello", "Help me", "Stop", "Thank you", "Yes"]; y = np.array([L.index(l) + 1 for l in m["label"]])
        eog = np.load(os.path.join(R4, "s%02d_eog.npz" % s))["v22"][m["trial"].values.astype(int)]
        ref = float(np.load(os.path.join(R4, "s%02d_res.npz" % s))["primary__CORE2_noCR__obs"].mean())
        out.append(U("BCI2020", "S%02d" % s, ep.get_data(), y, (m["run"].values > 0).astype(int), [1], eog, 0.20, ref=ref))
    return out
DATASETS = [("Robot", load_robot), ("Thinking out loud", load_tol), ("Aguilera", lambda: load_tier2("trad", "Aguilera", 0.25) + load_tier2("gam", "Aguilera", 0.25)),
            ("FEIS", lambda: load_tier2("feis", "FEIS", 1 / 16)), ("KaraOne", lambda: load_tier2("kara", "KaraOne", 1 / 11)), ("BCI2020", load_bci)]

# ---------------- model ----------------
def fit_lp(F, tr, te, C, cr, y, pca, classes):
    M = building_matrices(F, tr, te, C, cr); LP = {}
    for g in CORE:
        A, Bm = M[g]
        if pca:
            k = int(min(A.shape[1], max(1, A.shape[0] // 10))); mu = A.mean(0)
            if not (np.isfinite(A).all() and np.isfinite(Bm).all()): raise RuntimeError("non-finite values in building %s before PCA" % g)
            try: Vt = np.linalg.svd(A - mu, full_matrices=False)[2][:k]
            except np.linalg.LinAlgError:                                   # LAPACK gesdd did not converge: same SVD with the slower, robust gesvd routine
                import scipy.linalg; Vt = scipy.linalg.svd(A - mu, full_matrices=False, lapack_driver="gesvd")[2][:k]; log("   note: PCA used gesvd fallback (building %s)" % g)
            A, Bm = (A - mu) @ Vt.T, (Bm - mu) @ Vt.T
        LP[g] = lda_logp(A, y[tr], Bm, classes)
    return LP
def vote(LP, w=None):
    P = np.stack([np.exp(LP[g]) for g in CORE]); w = np.ones(len(CORE)) if w is None or w.sum() == 0 else w
    return np.tensordot(w / w.sum(), P, 1).argmax(1)


def run_unit(u, pool):
    """pool = other units of the same dataset (for XS). Returns dict of mean balanced accuracy per variant (CR) + baseline noCR."""
    y, grp = u["y"], u["grp"]
    classes = np.unique(u["y"]); C = u["C"]; Fown = u["Fown"]; Fx = u["Fx"]
    others = [(p, p["Fx"], p["C"]) for p in pool]
    res = {vname(v): [] for v in VARIANTS}; res["noCR"] = []
    for k in u["tg"]:
        tro, teo = grp != k, grp == k
        def data(xs, rows_tr, rows_te):
            if not xs or not others: return Fown, rows_tr, rows_te, C, y                               # no other participant: XS = own data only
            F = {g: np.concatenate([Fx[g]] + [o[1][g] for o in others]) for g in CORE}
            n_o = sum(len(o[0]["y"]) for o in others)
            return (F, np.r_[rows_tr, np.ones(n_o, bool)], np.r_[rows_te, np.zeros(n_o, bool)],
                    np.concatenate([C] + [o[2] for o in others]), np.concatenate([y] + [o[0]["y"] for o in others]))
        res["noCR"].append(bacc(y[teo], classes[vote(fit_lp(Fown, tro, teo, C, False, y, 0, classes))]))
        for pca, xs in itertools.product((0, 1), (0, 1)):
            F, tr, te, CC, yy = data(xs, tro, teo); LP = fit_lp(F, tr, te, CC, True, yy, pca, classes)
            res[vname((pca, 0, xs))].append(bacc(y[teo], classes[vote(LP)]))
            itr = np.where(tro)[0]; ns = min(5, min(int((y[itr] == c).sum()) for c in classes))          # inner CV on own training trials
            w = np.zeros(len(CORE))
            if ns >= 2:
                pred = {g: np.zeros(len(itr), int) for g in CORE}
                for a, b in StratifiedKFold(ns, shuffle=True, random_state=42).split(itr, y[itr]):
                    ia, ib = np.zeros(len(y), bool), np.zeros(len(y), bool); ia[itr[a]] = True; ib[itr[b]] = True
                    Fi, tri, tei, Ci, yi = data(xs, ia, ib); LPi = fit_lp(Fi, tri, tei, Ci, True, yi, pca, classes)
                    for g in CORE: pred[g][b] = classes[LPi[g].argmax(1)]
                w = np.array([max(0.0, bacc(y[itr], pred[g]) - u["chance"]) for g in CORE])
            res[vname((pca, 1, xs))].append(bacc(y[teo], classes[vote(LP, w)]))
    return {k: float(np.mean(v)) for k, v in res.items() if v}

log("D-v3 start (protocol %s)" % (PROTO_SHA[:16] or "TEST"))
rows, repro = [], []
ONLY = [x for x in os.environ.get("D3_ONLY", "").split(",") if x]
for ds, loader in DATASETS:
    if ONLY and ds not in ONLY: continue
    units = loader()
    if not units: log("%s: no data found - skipped" % ds); continue
    groups = {}
    for u in units: groups.setdefault((u["pool"],) + u.get("labels", ("all",)) + u["shape"], []).append(u)   # XS pool: same recording type, labels, channels, length
    for u in units:
        fo = os.path.join(OUT, "%s_%s.json" % (ds.replace(" ", "_"), u["uid"].replace(" ", "_")))
        if os.path.exists(fo): r = json.load(open(fo))
        else:
            t0 = time.time(); pool = [p for p in groups[(u["pool"],) + u.get("labels", ("all",)) + u["shape"]] if p is not u]
            r = dict(dataset=ds, unit=u["uid"], part=u["part"], chance=u["chance"], N_pool=len(pool), **run_unit(u, pool)); r["ref_noCR"] = u["ref"]
            json.dump(r, open(fo, "w")); log("%s %s | CORE v2 %.3f | " % (ds, u["uid"], r["CORE v2"]) + " | ".join("%s %.3f" % (vname(v), r[vname(v)]) for v in VARIANTS[1:] if vname(v) in r) + " [%.1f min]" % ((time.time() - t0) / 60))
        if r.get("ref_noCR") is not None: repro.append(abs(r["noCR"] - r["ref_noCR"]))
        rows.append(r)
if ONLY: raise SystemExit("partial run (%s) finished - run without D3_ONLY for the selection" % ONLY)
if repro and max(repro) > 1e-9: raise SystemExit("STOP: CORE v2 (no regression) does not reproduce earlier results (max |diff| %.3g)" % max(repro))
log("reproduction of earlier CORE v2 (no regression): %d units, max |diff| %.2e" % (len(repro), max(repro) if repro else float("nan")))

# ---------------- selection (protocol section 4) ----------------
R = pd.DataFrame(rows); names = [vname(v) for v in VARIANTS]; R.to_csv(os.path.join(OUT, "dev_v3_per_unit.csv"), index=False)
for n in names: R[n] = R[n] - R.chance
P = R.groupby(["dataset", "part"])[names].mean().reset_index()                                     # Aguilera: mean of trad and gam
S = P.groupby("dataset")[names].mean(); Nd = P.groupby("dataset").size(); w = np.sqrt(Nd)
def pick(dsets):
    sc = {n: float((S.loc[dsets, n] * w[dsets]).sum() / w[dsets].sum()) for n in names}
    gains = {n: int(((S.loc[dsets, n] - S.loc[dsets, "CORE v2"]) > 0).sum()) for n in names}
    need = int(np.ceil(len(dsets) * 4 / 6))
    ok = [n for n in names if n != "CORE v2" and sc[n] > sc["CORE v2"] and gains[n] >= need]
    if not ok: return "CORE v2", sc, gains
    best = max(sc[n] for n in ok); near = [n for n in ok if sc[n] >= best - 0.005]
    return min(near, key=lambda n: (n.count("+"), -sc[n])), sc, gains
win, sc, gains = pick(list(S.index))
pd.set_option("display.width", 220)
print("\n=== D-v3: mean (accuracy - chance) after eye + muscle regression, per dataset (N participants) ===")
T = S.T.copy(); T.columns = ["%s (%d)" % (c, Nd[c]) for c in S.index]; T["weighted score"] = [sc[n] for n in names]
T["gain vs CORE v2"] = T["weighted score"] - sc["CORE v2"]; T["datasets improved"] = [gains[n] for n in names]
print(T.sort_values("weighted score", ascending=False).to_string(float_format=lambda v: "%+.4f" % v))
print("\nSELECTED by the frozen rule: %s" % win)
print("\nLeave-one-dataset-out check (rule applied to the other datasets, gain on the held-out one):")
for d in S.index:
    wd = pick([x for x in S.index if x != d])[0]
    print("   held out %-18s -> chosen %-12s gain on held-out dataset %+.4f" % (d, wd, S.loc[d, wd] - S.loc[d, "CORE v2"]))
T.to_csv(os.path.join(OUT, "dev_v3_summary.csv")); log("D-v3 SELECTED: %s" % win)
