"""DEVELOPMENT D-v2 (protocol sha256 47eafd61bef49c574e3e07c50e88a951a4e1c840ca9a561e1eb50c1b9ace598e): 8 CORE variants on development data.
C1 per-building classifier: NM (nearest class mean, current) | sLDA (shrinkage LDA, Ledoit-Wolf)
C2 vote: EQ (equal average, current) | ST (stacked multinomial logistic regression on building log-probs, inner 5-fold CV)
C3 temporal building: no | yes (low-pass < 12 Hz, 50-ms bin means, as a building)
Scores per participant: balanced accuracy without and after fold-wise virtual-EOG regression (addendum D). Selection on the latter."""
import os, json, time, hashlib, itertools, warnings
import numpy as np, pandas as pd, mne, pywt
from scipy.signal.windows import dpss
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from pyriemann.tangentspace import TangentSpace
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
B = os.environ.get("DEV_DIR", r"G:\PROJECTS\EEG speech")
PROTO_SHA = "47eafd61bef49c574e3e07c50e88a951a4e1c840ca9a561e1eb50c1b9ace598e"
TEST = os.environ.get("DEV_TEST") == "1"
if not TEST and hashlib.sha256(open(os.path.join(B, "dev_protocol_D-v2.txt"), "rb").read()).hexdigest() != PROTO_SHA:
    raise SystemExit("STOP: protocol changed")
OUT = os.path.join(B, "dev_v2_results"); os.makedirs(OUT, exist_ok=True)
SF = 250.0
BANDS = {"slow": (1, 4), "theta": (4, 8), "alpha": (8, 13), "lowbeta": (13, 20), "highbeta": (20, 30), "lowgamma": (30, 45), "highgamma": (55, 100)}
CORE = ["theta", "alpha", "lowbeta", "highbeta", "cov", "wavelet", "stats"]

def log(s):
    print(s, flush=True)
    with open(os.path.join(OUT, "dev_v2_log.txt"), "a", encoding="utf-8") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + s + "\n")

def oas(S, n):
    q = S.shape[0]; mu = np.trace(S) / q; a = np.mean(S ** 2); den = (n + 1) * (a - mu ** 2 / q)
    rho = 1.0 if den == 0 else min((a + mu ** 2) / den, 1.0)
    return (1 - rho) * S + rho * mu * np.eye(q)

def features(X, sf):
    n, C, T = X.shape; K = 3
    tap = dpss(T, 2.0, K); F = np.fft.rfft(X[:, None] * tap[None, :, None, :], axis=-1); fr = np.fft.rfftfreq(T, 1 / sf)
    S = (np.abs(F) ** 2).mean(axis=1)
    out = {b: np.log(S[:, :, (fr >= lo) & (fr < hi)].mean(axis=2)) for b, (lo, hi) in BANDS.items()}
    m = (fr >= 4) & (fr < 30); fb, Sb = fr[m], S[:, :, m]
    m0, m2, m4 = Sb.sum(2), (Sb * fb ** 2).sum(2), (Sb * fb ** 4).sum(2); mob = np.sqrt(m2 / m0)
    out["stats"] = np.concatenate([np.log(m0), mob, np.sqrt(m4 / m2) / mob], axis=1)
    Fb = F[:, :, :, m]; cv = np.einsum("nkcf,nkdf->ncd", Fb, np.conj(Fb)).real / (K * m.sum())
    out["cov"] = np.stack([oas(c, K * m.sum()) for c in cv])
    co = pywt.wavedec(X, "db4", level=5, axis=-1)
    out["wavelet"] = np.concatenate([np.log(np.mean(s ** 2, axis=-1)) for d in co[1:4] for s in np.array_split(d, 4, axis=-1)], axis=1)
    return out

def temporal(X, sf):
    Y = mne.filter.filter_data(X.astype(np.float64), sf, None, 12.0, verbose=False)
    w = int(round(0.05 * sf)); nb = Y.shape[-1] // w
    return Y[..., :nb * w].reshape(Y.shape[0], Y.shape[1], nb, w).mean(-1).reshape(Y.shape[0], -1)

def unit(A): return A / np.linalg.norm(A, axis=1, keepdims=True)
def zs(A, B):
    mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1
    return (A - mu) / sd, (B - mu) / sd

def nm_logp(A, ya, B, classes):
    A, B = unit(A), unit(B)
    mu = np.stack([A[ya == c].sum(0) for c in classes]); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    sc = (A @ mu.T).std(); s = B @ mu.T / sc; s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))

def lw_shrinkage(Z):
    n, p = Z.shape; Z = Z - Z.mean(0); Z2 = Z ** 2
    tr = Z2.sum() / n; mu = tr / p
    beta_ = float(np.sum(Z2.sum(1) ** 2)); G = Z @ Z.T; delta_ = float(np.sum(G ** 2)) / n ** 2
    beta = (beta_ / n - delta_) / (p * n); delta = (delta_ - 2.0 * mu * tr + p * mu ** 2) / p
    beta = min(beta, delta)
    return 0.0 if beta == 0 else beta / delta

def lda_logp(A, ya, B, classes):
    n, p = A.shape; cls = [c for c in classes if np.any(ya == c)]
    pri = np.array([np.mean(ya == c) for c in cls]); M = np.stack([A[ya == c].mean(0) for c in cls])
    D = np.zeros(p); rows = []
    for c, pr, m in zip(cls, pri, M):
        Z = A[ya == c] - m; nc = len(Z); sd = Z.std(0); sd[sd == 0] = 1.0
        Zs = Z / sd; lam = lw_shrinkage(Zs); mu = (Zs ** 2).sum() / nc / p
        D += pr * lam * mu * sd ** 2; rows.append(np.sqrt(pr * (1 - lam) / nc) * Z)
    if np.any(D <= 0):
        m_ = LDA(solver="lsqr", shrinkage="auto").fit(A, ya); lp = m_.predict_log_proba(B)
        out = np.full((len(B), len(classes)), -50.0)
        for j, c in enumerate(m_.classes_): out[:, list(classes).index(c)] = lp[:, j]
        return out
    Xt = np.vstack(rows); Di = 1.0 / D
    K = np.eye(len(Xt)) + (Xt * Di) @ Xt.T
    Mt = (M * Di).T
    W = Mt - (Di[:, None] * Xt.T) @ np.linalg.solve(K, Xt @ Mt)
    icpt = -0.5 * np.einsum("kp,pk->k", M, W) + np.log(pri)
    s = B @ W + icpt; s = s - s.max(1, keepdims=True); lp = s - np.log(np.exp(s).sum(1, keepdims=True))
    out = np.full((len(B), len(classes)), -50.0)
    for j, c in enumerate(cls): out[:, list(classes).index(c)] = lp[:, j]
    return out

def building_matrices(F, tr_, te_, CONF, cr):
    Ca, Cb = zs(CONF[tr_], CONF[te_]); Ca1, Cb1 = np.c_[np.ones(len(Ca)), Ca], np.c_[np.ones(len(Cb)), Cb]
    M = {}
    for g, V in F.items():
        if g == "cov":
            ts = TangentSpace(metric="riemann").fit(V[tr_]); A, Bm = ts.transform(V[tr_]), ts.transform(V[te_])
        else:
            A, Bm = V[tr_].reshape(tr_.sum(), -1), V[te_].reshape(te_.sum(), -1)
        A, Bm = zs(A, Bm)
        if cr:
            b = np.linalg.lstsq(Ca1, A, rcond=None)[0]; A, Bm = A - Ca1 @ b, Bm - Cb1 @ b
        M[g] = (A, Bm)
    return M

def predict(M, ya, classes, blds, clf, vote, rs):
    f = nm_logp if clf == "NM" else lda_logp
    LP = {g: f(M[g][0], ya, M[g][1], classes) for g in blds}
    if vote == "EQ":
        P = np.mean([np.exp(LP[g]) for g in blds], 0); return classes[P.argmax(1)]
    oof = np.zeros((len(ya), len(blds) * len(classes)))
    for i, j in StratifiedKFold(5, shuffle=True, random_state=rs).split(ya, ya):
        oof[j] = np.concatenate([f(M[g][0][i], ya[i], M[g][0][j], classes) for g in blds], axis=1)
    st = LogisticRegression(max_iter=2000).fit(oof, ya)
    return st.predict(np.concatenate([LP[g] for g in blds], axis=1))

VARIANTS = list(itertools.product(("NM", "sLDA"), ("EQ", "ST"), (False, True)))
def vname(v): return "%s+%s%s" % (v[0], v[1], "+T" if v[2] else "")

def run_participant(tag, X, y, grp, groups, CONF):
    F = features(X, SF); FT = dict({g: F[g] for g in CORE}, temporal=temporal(X, SF))
    classes = np.unique(y); res = {}
    for k in groups:
        tr_, te_ = grp != k, grp == k
        for cr in (False, True):
            M = building_matrices(FT, tr_, te_, CONF, cr)
            for v in VARIANTS:
                blds = CORE + (["temporal"] if v[2] else [])
                pred = predict(M, y[tr_], classes, blds, v[0], v[1], 42 + int(k))
                res.setdefault((vname(v), "CR" if cr else "noCR"), []).append(bacc(y[te_], pred))
    out = {"%s|%s" % key: float(np.mean(val)) for key, val in res.items()}
    log("%s | " % tag + " | ".join("%s %.3f/%.3f" % (vname(v), out["%s|noCR" % vname(v)], out["%s|CR" % vname(v)]) for v in VARIANTS))
    return out

REPRO = []
def repro(fn, cond, out, tag):
    if not os.path.exists(fn): log("%s: no addendum D file for reproduction check" % tag); return
    z = np.load(fn)
    d = max(abs(z["%s__CORE_noCR__obs" % cond].mean() - out["NM+EQ|noCR"]), abs(z["%s__CORE_CR__obs" % cond].mean() - out["NM+EQ|CR"]))
    REPRO.append(d); log("%s reproduction of addendum D CORE (without / after regression): max |diff| %.2e" % (tag, d))

def robot():
    rows = []
    for p in ([4, 12] if TEST else range(4, 16)):
        P = os.path.join(B, "robot_speech", "prep", "p%02d_%s")
        use_d = os.path.exists(P % (p, "cleanD-epo.fif"))
        info = json.load(open(P % (p, "cleanD.json" if use_d else "clean.json")))
        if info.get("excluded"): log("robot P%02d excluded by plan rule" % p); continue
        ep = mne.read_epochs(P % (p, "cleanD-epo.fif" if use_d else "clean-epo.fif"), preload=True)
        ep.crop(0.0, 1.98, include_tmax=False); meta = ep.metadata.reset_index(drop=True); X = ep.get_data() * 1e6
        sel = np.where(meta["mode"].values == "silent")[0]
        v22 = np.load(P % (p, "vEOG_D.npz"), allow_pickle=True)["v22"][meta["trial"].values[sel].astype(int)]
        blk = meta["block"].values[sel]
        out = run_participant("robot P%02d" % p, X[sel], meta["word"].values[sel].astype(int), blk, sorted(set(blk)), v22)
        repro(os.path.join(B, "robot_speech", "results_D", "p%02d_D.npz" % p), "silent", out, "robot P%02d" % p)
        rows.append(dict(dataset="robot", P=p, chance=0.20, **out))
    return rows

def tol():
    rows = []
    for s in ([1] if TEST else range(1, 11)):
        P = os.path.join(B, "thinking_out_loud", "prep", "p%02d_%s")
        info = json.load(open(P % (s, "cleanC_V1.json")))
        if not info["inner"]["included"]: log("TOL P%02d inner excluded by plan rule" % s); continue
        ep = mne.read_epochs(P % (s, "cleanC_V1-epo.fif"), preload=True)
        ep.crop(0.0, 2.5, include_tmax=False); meta = ep.metadata.reset_index(drop=True); X = ep.get_data() * 1e6
        usable = info["inner"]["usable_sessions"]
        sel = np.where((meta["cond"].values == "inner") & meta["session"].isin(usable).values)[0]
        v22 = np.load(P % (s, "vEOG_D.npz"), allow_pickle=True)["v22"][meta["gid"].values[sel].astype(int)]
        ses = meta["session"].values[sel]
        out = run_participant("TOL P%02d" % s, X[sel], meta["word"].values[sel].astype(int), ses, usable, v22)
        repro(os.path.join(B, "thinking_out_loud", "results", "p%02d_D.npz" % s), "inner", out, "TOL P%02d" % s)
        rows.append(dict(dataset="TOL", P=s, chance=0.25, **out))
    return rows

log("D-v2 start (protocol %s)" % PROTO_SHA[:16])
R = pd.DataFrame(robot() + tol()); R.to_csv(os.path.join(OUT, "dev_v2_per_participant.csv"), index=False)
if REPRO and max(REPRO) > 1e-9:
    raise SystemExit("STOP: current CORE does not reproduce addendum D (max |diff| %.3g) - results not trustworthy" % max(REPRO))
log("reproduction check: %d participants, max |diff| %.2e" % (len(REPRO), max(REPRO) if REPRO else float("nan")))
S = []
for v in VARIANTS:
    n = vname(v); r = dict(variant=n, n_changes=sum([v[0] == "sLDA", v[1] == "ST", v[2]]))
    for ds in ("robot", "TOL"):
        d = R[R.dataset == ds]
        r["%s_noCR" % ds] = (d["%s|noCR" % n] - d.chance).mean(); r["%s_CR" % ds] = (d["%s|CR" % n] - d.chance).mean()
    r["score_CR"] = (r["robot_CR"] + r["TOL_CR"]) / 2; r["score_noCR"] = (r["robot_noCR"] + r["TOL_noCR"]) / 2
    S.append(r)
S = pd.DataFrame(S).sort_values(["score_CR", "n_changes"], ascending=[False, True])
pd.set_option("display.width", 200)
print("\n=== D-v2: mean (accuracy - chance); selection score = mean over datasets AFTER virtual-EOG regression (CR) ===")
print(S.to_string(index=False, float_format=lambda x: "%+.4f" % x))
base = S[S.variant == "NM+EQ"].iloc[0]["score_CR"]; best = S.iloc[0]
cand = S[(S.score_CR >= best.score_CR - 0.005)].sort_values(["n_changes", "score_CR"], ascending=[True, False]).iloc[0]
winner = cand.variant if cand.score_CR > base else "NM+EQ (current CORE; no variant exceeds it)"
print("\ncurrent CORE score_CR %+.4f | best %s %+.4f | rule (within 0.005 -> simpler): %s" % (base, best.variant, best.score_CR, winner))
S.to_csv(os.path.join(OUT, "dev_v2_summary.csv"), index=False)
log("D-v2 SELECTED: %s" % winner)
