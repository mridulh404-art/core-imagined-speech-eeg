"""TIER 2 RUN - analysis plan v3 + erratum E-1 + erratum E-2 (exploratory external validation of the frozen CORE model).
Units: Aguilera traditional (trad), Aguilera gamified (gam), FEIS (feis), KaraOne (kara).
Stage 1 per participant: load -> integrity -> notch (measured mains) -> 250 Hz -> PREP robust reference -> bad channels
         -> virtual/real EOG features -> ICA (Picard extended) + ICLabel eye removal -> autoreject -> CORE/MDM/LR_cov analyses.
Stage 2 (after stage 1 for all units): EEGNet-8,2 and ShallowConvNet (addendum B settings) on the same folds.
Resumable: every finished piece is saved and skipped on re-run."""
import os, sys, re, json, time, glob, hashlib, warnings, traceback, importlib.util
import numpy as np, pandas as pd, mne, pywt
from scipy.signal import welch
from scipy.signal.windows import dpss
import pyprep, mne_icalabel, autoreject
from pyprep.reference import Reference
from pyprep.find_noisy_channels import NoisyChannels
from mne_icalabel.iclabel import iclabel_label_components
from autoreject import AutoReject
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM
warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
import logging; logging.getLogger("pyprep").setLevel(logging.ERROR)
NoisyChannels.find_bad_by_PSD = lambda self, *a, **k: None          # PSD criterion off (plan v1/v2, addendum D)

TEST = os.environ.get("T2_TEST") == "1"
T2 = os.environ.get("T2_DIR", r"G:\PROJECTS\EEG speech\tier2")
ONLY = [u for u in os.environ.get("T2_UNITS", "trad,gam,feis,kara").split(",") if u]
STAGE = os.environ.get("T2_STAGE", "1")                             # "1" = preprocessing + CORE/MDM/LR, "2" = deep nets
N_PERM, SEED, SF = (5 if TEST else 1000), 42, 250.0
ICA_MAX = 300 if TEST else 3000
DN_SEEDS = [42, 43] if TEST else [42, 43, 44, 45, 46]
DN_MAX_EPOCHS = 3 if TEST else 300
PREP_DIR, RES_DIR = os.path.join(T2, "prep"), os.path.join(T2, "results")
LOG = os.path.join(T2, "tier2_log.txt")
PLAN_SHA = {"analysis_plan_v3.txt": "39aebdb7fd1692f21167aea1badfd1eb740a15928f6d8c049d169c3fe041f30a",
            "analysis_plan_v3_erratum_E1.txt": "f48eb8710790c4ca288369561cf4b29098257f5732bd8a74e49bdc6c09925531"}
BANDS = {"slow": (1, 4), "theta": (4, 8), "alpha": (8, 13), "lowbeta": (13, 20),
         "highbeta": (20, 30), "lowgamma": (30, 45), "highgamma": (55, 100)}
CORE = ["theta", "alpha", "lowbeta", "highbeta", "cov", "wavelet", "stats"]
ALLB = CORE + ["slow", "lowgamma", "highgamma"]
XB = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (55, 100)]
CRIT = ("bad_by_nan", "bad_by_flat", "bad_by_deviation", "bad_by_hf_noise",
        "bad_by_correlation", "bad_by_SNR", "bad_by_dropout", "bad_by_ransac")
os.makedirs(PREP_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + s + "\n")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

VERS = {"mne": (mne.__version__, "1.12.1"), "pyprep": (pyprep.__version__, "0.9.0"),
        "mne_icalabel": (mne_icalabel.__version__, "0.10.0"), "autoreject": (autoreject.__version__, "0.5.1")}
if not TEST:
    bad_v = {k: v for k, v in VERS.items() if v[0] != v[1]}
    if bad_v:
        raise SystemExit("STOP: versions differ from plan: %s" % bad_v)
    if not os.environ.get("E2_SHA"):
        raise SystemExit("STOP: set E2_SHA to the SHA-256 printed when erratum E-2 was written")
    if not os.environ.get("E3_SHA"):
        raise SystemExit("STOP: set E3_SHA to the SHA-256 printed when erratum E-3 was written")
    for fn, h in list(PLAN_SHA.items()) + [("analysis_plan_v3_erratum_E2.txt", os.environ["E2_SHA"]), ("analysis_plan_v3_erratum_E3.txt", os.environ["E3_SHA"])]:
        p = os.path.join(T2, fn)
        if not os.path.exists(p) or sha(p) != h:
            raise SystemExit("STOP: %s missing or changed (expected sha256 %s)" % (fn, h))
    log("plans verified: plan v3, E-1, E-2 (sha256 %s), E-3 (sha256 %s)" % (os.environ["E2_SHA"], os.environ["E3_SHA"]))

# =====================================================================================================
# frozen feature code (identical to plan v1/v2 and addendum D)
# =====================================================================================================
def oas(S, n):
    q = S.shape[0]; mu = np.trace(S) / q; a = np.mean(S ** 2); den = (n + 1) * (a - mu ** 2 / q)
    rho = 1.0 if den == 0 else min((a + mu ** 2) / den, 1.0)
    return (1 - rho) * S + rho * mu * np.eye(q)

def features(X, sf):
    n, C, T = X.shape; K = 3
    tap = dpss(T, 2.0, K)
    F = np.fft.rfft(X[:, None] * tap[None, :, None, :], axis=-1)
    fr = np.fft.rfftfreq(T, 1 / sf)
    S = (np.abs(F) ** 2).mean(axis=1)
    out = {b: np.log(S[:, :, (fr >= lo) & (fr < hi)].mean(axis=2)) for b, (lo, hi) in BANDS.items()}
    m = (fr >= 4) & (fr < 30); fb, Sb = fr[m], S[:, :, m]
    m0, m2, m4 = Sb.sum(2), (Sb * fb ** 2).sum(2), (Sb * fb ** 4).sum(2); mob = np.sqrt(m2 / m0)
    out["stats"] = np.concatenate([np.log(m0), mob, np.sqrt(m4 / m2) / mob], axis=1)
    Fb = F[:, :, :, m]
    cv = np.einsum("nkcf,nkdf->ncd", Fb, np.conj(Fb)).real / (K * m.sum())
    out["cov"] = np.stack([oas(c, K * m.sum()) for c in cv])
    co = pywt.wavedec(X, "db4", level=5, axis=-1)
    out["wavelet"] = np.concatenate([np.log(np.mean(s ** 2, axis=-1)) for d in co[1:4] for s in np.array_split(d, 4, axis=-1)], axis=1)
    return out

def exg_features(X, sf):
    T = X.shape[-1]; tap = dpss(T, 2.0, 3); fr = np.fft.rfftfreq(T, 1 / sf)
    S = (np.abs(np.fft.rfft((X - X.mean(-1, keepdims=True))[:, None] * tap[None, :, None, :], axis=-1)) ** 2).mean(axis=1)
    return np.concatenate([np.log(S[:, :, (fr >= lo) & (fr < hi)].mean(axis=2)) for lo, hi in XB] + [np.log(X.var(axis=-1))], axis=1)

def eye22(W, base, sf):
    sg = np.concatenate([(seg.mean(axis=-1) - base) for seg in np.array_split(W, 4, axis=-1)], axis=1) * 1e6
    return np.concatenate([sg, exg_features(W, sf)], axis=1)

def probs(A, ya, B, classes):
    mu = np.stack([A[ya == c].sum(0) for c in classes]); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    sc = (A @ mu.T).std(); s = B @ mu.T / sc; e = np.exp(s - s.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def unit(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)

def zs(A, B):
    mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1
    return (A - mu) / sd, (B - mu) / sd

def analyse_generic(tag, X, y, grp, groups, sf, classes, CONF, extra, F=None):
    """Addendum D4, unchanged: leave-one-group-out; CORE/ALL without, after real and after sham confound regression;
    permutations of labels within groups. Adds (plan v3 S2) MDM and LR_cov on observed labels only."""
    tm = time.time()
    F = features(X, sf) if F is None else F
    for k in groups:
        missing = set(classes) - set(y[grp != k])
        if missing:
            raise RuntimeError("%s: training fold without class %s" % (tag, sorted(missing)))
    prep = []
    for k in groups:
        tr_, te_ = grp != k, grp == k
        Ca, Cb = zs(CONF[tr_], CONF[te_]); Ca1, Cb1 = np.c_[np.ones(len(Ca)), Ca], np.c_[np.ones(len(Cb)), Cb]
        srng = np.random.default_rng(SEED + 1000 * int(k))
        Cs = CONF.copy()
        for kk in groups:
            ix = np.where(grp == kk)[0]; Cs[ix] = CONF[srng.permutation(ix)]
        Sa, Sb = zs(Cs[tr_], Cs[te_]); Sa1, Sb1 = np.c_[np.ones(len(Sa)), Sa], np.c_[np.ones(len(Sb)), Sb]
        Z = {"noCR": {}, "CR": {}, "sham": {}}
        lr = None
        for g in ALLB:
            if g == "cov":
                ts = TangentSpace(metric="riemann").fit(F["cov"][tr_]); A, B = ts.transform(F["cov"][tr_]), ts.transform(F["cov"][te_])
            else:
                A, B = F[g][tr_].reshape(tr_.sum(), -1), F[g][te_].reshape(te_.sum(), -1)
            A, B = zs(A, B)
            if g == "cov":
                lr = (A.copy(), B.copy())
            Z["noCR"][g] = (unit(A), unit(B))
            b1 = np.linalg.lstsq(Ca1, A, rcond=None)[0]; Z["CR"][g] = (unit(A - Ca1 @ b1), unit(B - Cb1 @ b1))
            b2 = np.linalg.lstsq(Sa1, A, rcond=None)[0]; Z["sham"][g] = (unit(A - Sa1 @ b2), unit(B - Sb1 @ b2))
        ctl = {nm_: zs(M[tr_], M[te_]) for nm_, M in extra.items()}
        prep.append((tr_, te_, Z, ctl, lr))

    def run(yv):
        res = {}
        for tr_, te_, Z, ctl, lr in prep:
            ya, yb = yv[tr_], yv[te_]
            for t_, ZZ in Z.items():
                P = {g: probs(ZZ[g][0], ya, ZZ[g][1], classes) for g in ALLB}
                res.setdefault("CORE_" + t_, []).append(bacc(yb, classes[np.mean([P[g] for g in CORE], 0).argmax(1)]))
                res.setdefault("ALL_" + t_, []).append(bacc(yb, classes[np.mean([P[g] for g in ALLB], 0).argmax(1)]))
                if t_ == "CR":
                    for g in ALLB:
                        res.setdefault(g + "_CR", []).append(bacc(yb, classes[P[g].argmax(1)]))
            for nm_, (A, B) in ctl.items():
                res.setdefault(nm_, []).append(bacc(yb, LogisticRegression(max_iter=2000).fit(A, ya).predict(B)))
        return res

    obs = run(y)
    for tr_, te_, Z, ctl, lr in prep:                           # competitors, observed labels only
        obs.setdefault("MDM", []).append(bacc(y[te_], MDM(metric="riemann").fit(F["cov"][tr_], y[tr_]).predict(F["cov"][te_])))
        obs.setdefault("LR_cov", []).append(bacc(y[te_], LogisticRegression(max_iter=2000).fit(lr[0], y[tr_]).predict(lr[1])))
    rng = np.random.default_rng(SEED)
    null = {k: [] for k in obs if k not in ("MDM", "LR_cov")}
    for it in range(N_PERM):
        yp = y.copy()
        for k in groups:
            ix = np.where(grp == k)[0]; yp[ix] = y[rng.permutation(ix)]
        r = run(yp)
        for k in null:
            null[k].append(np.mean(r[k]))
        if (it + 1) % 250 == 0:
            print("    %s permutations %d/%d [%.1f min]" % (tag, it + 1, N_PERM, (time.time() - tm) / 60), flush=True)
    out = {}
    for k in obs:
        out[k + "__obs"] = np.array(obs[k])
        if k in null:
            out[k + "__null"] = np.array(null[k])
    pv = lambda k: (1 + np.sum(np.array(null[k]) >= np.mean(obs[k]))) / (1 + N_PERM)
    log("%s: CORE %.3f (p %.4f) | after vEOG regression %.3f (p %.4f) | sham %.3f | MDM %.3f | LR_cov %.3f | %s [%.1f min]"
        % (tag, np.mean(obs["CORE_noCR"]), pv("CORE_noCR"), np.mean(obs["CORE_CR"]), pv("CORE_CR"), np.mean(obs["CORE_sham"]),
           np.mean(obs["MDM"]), np.mean(obs["LR_cov"]),
           " | ".join("%s %.3f (p %.4f)" % (k, np.mean(obs[k]), pv(k)) for k in extra), (time.time() - tm) / 60))
    return out

def make_ar(n_ch):
    return AutoReject(n_interpolate=np.array([k for k in (1, 4, 8, 16) if k < n_ch]), consensus=np.linspace(0, 1, 11),
                      random_state=42, n_jobs=1, verbose=False)

# =====================================================================================================
# loaders
# =====================================================================================================
M1005 = mne.channels.make_standard_montage("standard_1005")
POS = {k.upper(): v for k, v in M1005.get_positions()["ch_pos"].items()}
POSTFIX = {k.upper(): v for k, v in mne.channels.make_standard_montage("standard_postfixed").get_positions()["ch_pos"].items()}

def set_positions(raw, extra=()):
    pos = {}
    for ch in raw.ch_names:
        u = ch.upper()
        if u in POS: pos[ch] = POS[u]
        elif u in extra and u in POSTFIX: pos[ch] = POSTFIX[u]
        else: raise RuntimeError("no template position for channel %s" % ch)
    raw.set_montage(mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head"))

AG_CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8",
         "Fz", "Cz", "Pz", "M1", "M2", "AFz", "CPz", "POz"]                     # XDF header = authors' chanlocs (plan v3 1.2)
AG_WORDS = ["AVANZAR", "RETROCEDER", "DERECHA", "IZQUIERDA"]
AG_OVTK = {"OVTK_StimulationId_Label_01": "AVANZAR", "OVTK_StimulationId_Label_02": "RETROCEDER",
           "OVTK_StimulationId_Label_03": "DERECHA", "OVTK_StimulationId_Label_04": "IZQUIERDA"}   # authors' Lua/MOABB mapping

def ag_raw(subj):
    return os.path.join(T2, "aguilera", "raw", "S%02d_%s" % (subj, "%s"))

def trad_trials(onsets, desc):
    """Each trial = 3 markers of the same label 1.4 s apart (repetitions at 5.6/7.0/8.4 s); window from the 2nd marker, 2.8 s."""
    o = np.asarray(onsets, float); d = np.asarray(desc)
    keep = np.array([x.startswith("OVTK_StimulationId_Label_0") for x in d]); o, d = o[keep], d[keep]
    order = np.argsort(o, kind="stable"); o, d = o[order], d[order]
    if len(o) % 3:
        raise RuntimeError("marker count %d not a multiple of 3" % len(o))
    rows = []
    for i in range(0, len(o), 3):
        lab = set(d[i:i + 3]); gaps = np.diff(o[i:i + 3])
        if len(lab) != 1 or np.any(np.abs(gaps - 1.4) > 0.05):
            raise RuntimeError("markers %d-%d do not form a trial (%s, gaps %s)" % (i, i + 2, lab, gaps))
        lab = lab.pop()
        if lab == "OVTK_StimulationId_Label_05":
            continue                                           # black-screen dummy trial
        rows.append((o[i + 1], AG_OVTK[lab]))
    return pd.DataFrame(rows, columns=["onset", "label"])

def load_trad(subj):
    raw = mne.io.read_raw_edf(ag_raw(subj) % "traditional.edf", preload=True)
    tr = trad_trials(raw.annotations.onset, raw.annotations.description)
    gy = [c for c in raw.ch_names if c.startswith("Gyro")]
    raw.drop_channels(gy)
    exp = ["Channel %d" % i for i in range(1, 25)]
    if raw.ch_names != exp:
        raise RuntimeError("unexpected EDF channel names %s" % raw.ch_names)
    raw.rename_channels(dict(zip(exp, AG_CH))); raw.set_channel_types({c: "eeg" for c in AG_CH})
    raw._data *= 1e-6                                          # E-3 E3.1: EDF unit field empty, values are microvolts
    cnt = tr["label"].value_counts().to_dict()
    if len(tr) != 40 or set(cnt.values()) != {10}:
        raise RuntimeError("traditional trials %d %s (expected 40, 10 per word)" % (len(tr), cnt))
    return dict(raw=raw, trials=tr, win=2.8, eog=None, info={"n_trials": len(tr), "per_word": cnt, "gyro_dropped": gy, "unit": "microvolts (E-3 E3.1)"})

def read_sheet(subj):
    x = os.path.join(T2, "aguilera", "raw", "error_quantification.xlsx")
    sh = pd.read_excel(x, sheet_name="S%d." % subj, header=None)
    hdr = sh.iloc[:3].astype(str).values
    tracks = []
    for t, c in enumerate((1, 3, 5)):
        if "TRACK %d" % (t + 1) not in hdr[1, c].upper() or hdr[2, c].strip().lower() != "expected" or hdr[2, c + 1].strip().lower() != "said":
            raise RuntimeError("sheet S%d. header not as expected at column %d: %s" % (subj, c, hdr[:, c:c + 2].tolist()))
        exp_, said = [], []
        for r in range(3, len(sh)):
            e = sh.iat[r, c]
            if pd.isna(e) or str(e).strip() == "":
                break
            exp_.append(str(e).strip().upper()); said.append("" if pd.isna(sh.iat[r, c + 1]) else str(sh.iat[r, c + 1]).strip())
        tracks.append((exp_, said))
    return tracks

def sheet_total(subj):
    """E-4: the authors' error total written at the top of the sheet (column H): 'NO ERRORS', 'N ERRORS', 'N ERROR', 'N Errores'."""
    sh = pd.read_excel(os.path.join(T2, "aguilera", "raw", "error_quantification.xlsx"), sheet_name="S%d." % subj, header=None)
    v = str(sh.iat[0, 7]).strip().lower()
    if v.startswith("no error"): return 0
    m = re.match(r"(\d+)\s*(errors?|errores)\b", v)
    return int(m.group(1)) if m else None

def said_class(s):
    u = s.strip().lower()
    if "incorrect word" in u: return "incorrect"
    if "vocalized before cue" in u: return "early"
    if u == "no word": return "noword"
    if re.fullmatch(r"[ardi]", u): return "ok"
    return "unknown"

def gam_trials(m_t, m_s, eeg_t0):
    """Trial = word marker followed by the next marker 'Spoken <same word>' 1.3-1.5 s later; window 0-1.4 s from the word."""
    rows = []
    for i in range(len(m_s) - 1):
        w = m_s[i].strip().upper()
        if w in AG_WORDS and m_s[i + 1].strip().upper() == "SPOKEN " + w and 1.3 <= m_t[i + 1] - m_t[i] <= 1.5:
            rows.append((m_t[i] - eeg_t0, w))
    tr = pd.DataFrame(rows, columns=["onset", "label"])
    gaps = np.diff(tr["onset"].values); med = np.median(gaps)
    cuts = np.where(gaps > 3 * med)[0]
    if len(cuts) != 2:
        raise RuntimeError("found %d maze breaks (gaps > 3 x median %.2f s), expected 2" % (len(cuts), med))
    maze = np.zeros(len(tr), int); maze[cuts[0] + 1:] = 1; maze[cuts[1] + 1:] = 2
    tr["group"] = maze
    return tr

def load_gam(subj):
    spec = importlib.util.spec_from_file_location("moabb_xdf", os.path.join(T2, "tools", "moabb_xdf.py"))
    mx = importlib.util.module_from_spec(spec); spec.loader.exec_module(mx)
    streams, _ = mx.read_xdf(os.path.join(T2, "aguilera", "raw", "S%02d_gamified.xdf" % subj))
    eeg = [s for s in streams if s["info"]["type"][0] == "EEG"]; mk = [s for s in streams if s["info"]["type"][0] == "Markers"]
    if len(eeg) != 1 or len(mk) != 1:
        raise RuntimeError("expected 1 EEG + 1 marker stream, got %d + %d" % (len(eeg), len(mk)))
    eeg, mk = eeg[0], mk[0]
    sf = float(eeg["info"]["nominal_srate"][0])
    labels, units = [], []
    try:
        for c in eeg["info"]["desc"][0]["channels"][0]["channel"]:
            labels.append(c["label"][0]); units.append((c.get("unit") or [""])[0] or "")
    except (KeyError, IndexError, TypeError):
        pass
    if labels != AG_CH:
        raise RuntimeError("XDF channel labels %s differ from plan v3 1.2" % labels)
    X = np.asarray(eeg["time_series"], float).T
    uset = set(u.lower() for u in units if u)
    if uset - {"microvolts", "uv", "microvolt"}:
        raise RuntimeError("XDF unit field %s - not microvolts as E-3 E3.1 states" % sorted(uset))
    scale = 1e-6; sd = float("nan")                           # E-3 E3.1: values are microvolts (same Smarting system)
    why = "microvolts (E-3 E3.1; unit field %s)" % (sorted(uset) or "empty")
    raw = mne.io.RawArray(X * scale, mne.create_info(AG_CH, sf, "eeg"))
    tr = gam_trials(np.asarray(mk["time_stamps"], float), [str(t[0]) for t in mk["time_series"]], float(eeg["time_stamps"][0]))
    tracks = read_sheet(subj)
    status = []
    for k in range(3):
        words = list(tr.loc[tr.group == k, "label"])
        if words != tracks[k][0]:
            raise RuntimeError("maze %d: marker words (%d) differ from sheet TRACK %d Expected (%d)" % (k + 1, len(words), k + 1, len(tracks[k][0])))
        status += [said_class(s) for s in tracks[k][1]]
    tr["said"] = status
    unk = tr[tr.said == "unknown"]
    if len(unk):                                               # E-4: the authors' error total decides
        total = sheet_total(subj); coded = int(tr.said.isin(["incorrect", "early", "noword"]).sum())
        if total is None or coded != total:
            raise RuntimeError("unrecognised Said entries %s; coded errors %d vs authors' total %s" % (list(unk.index), coded, total))
        tr.loc[tr.said == "unknown", "said"] = "ok"
        log("gam S%02d: Said entries at trials %s are not error codes; coded errors %d = authors' total -> counted as correct (E-4)" % (subj, list(unk.index), coded))
    return dict(raw=raw, trials=tr, win=1.4, eog=None,
                info={"n_trials": len(tr), "maze_sizes": tr.group.value_counts().sort_index().tolist(), "unit": why,
                      "said": tr.said.value_counts().to_dict()})

FEIS_CH = ["F3", "FC5", "AF3", "F7", "T7", "P7", "O1", "O2", "P8", "T8", "F8", "AF4", "FC6", "F4"]
def load_feis(subj):
    fn = os.path.join(T2, "feis", "data", "%02d" % subj, "full_eeg.csv")
    d = pd.read_csv(fn)
    if list(d.columns[2:16]) != FEIS_CH or "Stage" not in d or "Label" not in d or "Epoch" not in d:
        raise RuntimeError("FEIS columns not as expected: %s" % list(d.columns))
    sf = 256.0
    stage = d["Stage"].values; ep = d["Epoch"].values
    rows = []
    for e in pd.unique(ep):
        ix = np.where((ep == e) & (stage == "thinking"))[0]
        if len(ix) != 1280 or np.any(np.diff(ix) != 1):
            raise RuntimeError("epoch %s thinking stage has %d samples" % (e, len(ix)))
        lab = pd.unique(d["Label"].values[ix])
        if len(lab) != 1:
            raise RuntimeError("epoch %s has labels %s" % (e, lab))
        rows.append((ix[0] / sf, str(lab[0])))
    tr = pd.DataFrame(rows, columns=["onset", "label"])
    raw = mne.io.RawArray(d[FEIS_CH].values.T.astype(float) * 1e-6, mne.create_info(FEIS_CH, sf, "eeg"))
    return dict(raw=raw, trials=tr, win=5.0, eog=None,
                info={"n_trials": len(tr), "per_label_min": int(tr.label.value_counts().min()), "n_labels": int(tr.label.nunique()),
                      "note": "epochs concatenated; 1-s inter-epoch gaps not in file (E-2)"})

KARA_SCALP = ['FP1', 'FPZ', 'FP2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'FT7', 'FC5', 'FC3', 'FC1',
              'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'TP7', 'CP5', 'CP3', 'CP1',
              'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ',
              'PO4', 'PO6', 'PO8', 'CB1', 'O1', 'OZ', 'O2', 'CB2']
KARA_IDS = ["MM05", "MM08", "MM09", "MM10", "MM11", "MM12", "MM14", "MM15", "MM16", "MM18", "MM19", "MM20", "MM21", "P02"]
def load_kara(subj):
    import scipy.io as sio
    pid = KARA_IDS[subj - 1]; base = os.path.join(T2, "karaone", "x", pid)
    cnt = sorted(glob.glob(os.path.join(base, "**", "*.cnt"), recursive=True))[0]
    ei = sorted(glob.glob(os.path.join(base, "**", "epoch_inds.mat"), recursive=True))[0]
    kd = sorted(glob.glob(os.path.join(base, "**", "kinect_data"), recursive=True))[0]
    raw = mne.io.read_raw_cnt(cnt, preload=False, verbose="error")
    up = {c.upper(): c for c in raw.ch_names}
    miss = [c for c in KARA_SCALP + ["VEO", "HEO"] if c not in up]
    if miss:
        raise RuntimeError("missing channels %s" % miss)
    raw.pick([up[c] for c in KARA_SCALP + ["HEO", "VEO"]]); raw.load_data()
    raw.set_channel_types({up["HEO"]: "eog", up["VEO"]: "eog"})
    raw.set_channel_types({up[c]: "eeg" for c in KARA_SCALP})
    E = sio.loadmat(ei)
    th = np.array([np.ravel(x)[:2] for x in np.ravel(E["thinking_inds"])], dtype=float)
    lab = re.findall(r"[^\s,]+", open(os.path.join(kd, "labels.txt"), errors="replace").read())
    if len(lab) != len(th):
        raise RuntimeError("labels %d != thinking windows %d" % (len(lab), len(th)))
    sf = raw.info["sfreq"]
    tr = pd.DataFrame({"onset": (th[:, 0] - 1) / sf, "label": lab})      # epoch_inds are MATLAB 1-based sample indices (E-2)
    if ((th[:, 1] - th[:, 0]) / sf).min() < 4.8:
        raise RuntimeError("a thinking window is shorter than the fixed 4.8 s window")
    eog = raw.get_data(picks=[up["HEO"], up["VEO"]])
    raw.drop_channels([up["HEO"], up["VEO"]])
    raw.rename_channels({up[c]: c for c in KARA_SCALP})
    return dict(raw=raw, trials=tr, win=4.8, eog=eog, info={"n_trials": len(tr), "cnt": os.path.basename(cnt)})

LOADERS = {"trad": load_trad, "gam": load_gam, "feis": load_feis, "kara": load_kara}
SUBJECTS = {"trad": list(range(1, 16)), "gam": list(range(1, 16)), "feis": list(range(1, 22)), "kara": list(range(1, 15))}
RANSAC = {"trad": False, "gam": False, "feis": False, "kara": True}
VIRT = {"trad": ("F8", "F7", "Fp1", "Fp2"), "gam": ("F8", "F7", "Fp1", "Fp2"), "feis": ("F8", "F7", "AF3", "AF4"),
        "kara": ("F8", "F7", "FP1", "FP2")}
STRAT = {"trad": True, "gam": False, "feis": True, "kara": True}
if TEST:
    SUBJECTS = {u: [1, 2] for u in SUBJECTS}

# =====================================================================================================
# preprocessing (addendum D common protocol, adapted per plan v3 / E-2)
# =====================================================================================================
def mains(raw):
    sf = raw.info["sfreq"]; n = raw.n_times
    a, b = int(min(60 * sf, n / 4)), int(min(180 * sf, n))
    seg = raw.get_data(start=a, stop=b)
    fq, psd = welch(seg - seg.mean(axis=1, keepdims=True), sf, nperseg=int(4 * sf), axis=1)
    med = np.median(psd, axis=0)
    def ratio(f0):
        if f0 + 5 >= sf / 2: return 0.0
        ins = (fq >= f0 - 0.5) & (fq <= f0 + 0.5)
        ar = ((fq >= f0 - 5) & (fq < f0 - 1.5)) | ((fq > f0 + 1.5) & (fq <= f0 + 5))
        return float(med[ins].max() / np.median(med[ar]))
    r = {f0: ratio(f0) for f0 in (50, 60, 100, 120)}
    base = 50.0 if r[50] >= r[60] else 60.0
    line = ([base] if max(r[50], r[60]) > 2.0 else []) + ([2 * base] if r[2 * base] > 2.0 else [])
    return line, r

def pf(unit_, s, n):
    return os.path.join(PREP_DIR, "%s_s%02d_%s" % (unit_, s, n))

def epochs_at(raw, onsets, tmin, tmax, meta=None):
    samp = np.round(np.asarray(onsets) * raw.info["sfreq"]).astype(int) + raw.first_samp
    ep = mne.Epochs(raw, np.c_[samp, np.zeros(len(samp), int), np.ones(len(samp), int)], tmin=tmin, tmax=tmax, baseline=None,
                    reject_by_annotation=False, metadata=meta, preload=True, verbose=False)
    if len(ep) != len(samp):
        raise RuntimeError("built %d of %d epochs" % (len(ep), len(samp)))
    return ep

def preprocess(u, s):
    t0 = time.time()
    d = LOADERS[u](s)
    raw, tr, win = d["raw"], d["trials"].reset_index(drop=True), d["win"]
    sf0 = raw.info["sfreq"]
    set_positions(raw, extra=("CB1", "CB2") if u == "kara" else ())
    a = min(50.0, raw.times[-1] / 4)
    hp = raw.copy().crop(a, min(a + 30.0, raw.times[-1])).filter(1.0, None, verbose=False)
    sd = float(np.median(hp.get_data(start=int(10 * sf0), stop=int(20 * sf0)).std(axis=1)) * 1e6)
    del hp
    if not (1.0 < sd < 200.0):
        raise RuntimeError("median EEG SD %.2f uV (1 Hz high-passed) - units not as planned" % sd)
    line, ratios = mains(raw)
    if line:
        raw.notch_filter(line, verbose=False)
    eog = d["eog"]
    if eog is not None:
        er = mne.io.RawArray(eog, mne.create_info(["HEO", "VEO"], sf0, "eog"))
        if line: er.notch_filter(line, picks="all", verbose=False)
        er.resample(SF, verbose=False); eog = er.get_data(); del er
    if sf0 != SF:
        raw.resample(SF, verbose=False)
    log("%s S%02d: %s | %.1f min at %.0f Hz -> %.0f Hz | median SD %.1f uV | mains ratio 50/60/100/120 %s -> notch %s | %s"
        % (u, s, d["info"], raw.times[-1] / 60, sf0, SF, sd, {k: round(v, 1) for k, v in ratios.items()}, line or "none",
           "RANSAC on" if RANSAC[u] else "RANSAC off"))
    names = list(raw.ch_names)
    ref = Reference(raw.copy(), {"ref_chs": names, "reref_chs": names}, ransac=RANSAC[u], random_state=42)
    try:
        ref.perform_reference()
    except ValueError as exc:                                  # E-6: pre-registered robust reference impossible -> excluded
        if "TooManyBad" not in str(exc): raise
        json.dump(dict(unit=u, subject=s, excluded=True, reason="robust reference failed: %s (E-6)" % str(exc)[:120], win=win,
                       loader=d["info"]), open(pf(u, s, "prep.json"), "w"), indent=1, default=str)
        log("%s S%02d EXCLUDED (E-6): robust reference could not be computed (%s)" % (u, s, str(exc)[:80])); return
    sig = np.asarray(ref.reference_signal).reshape(-1)
    raw._data -= sig[None, :]
    nd = NoisyChannels(raw, do_detrend=True, random_state=42)
    nd.find_all_bads(ransac=RANSAC[u], channel_wise=False)
    bd = nd.get_bads(as_dict=True)
    bad = sorted(set(str(c) for c in sum((list(bd.get(k, [])) for k in CRIT), [])))
    if len(bad) > len(names) // 4:                             # E-3 E3.2: decision under E-2 E2.9 = recording excluded
        json.dump(dict(unit=u, subject=s, excluded=True, reason="%d of %d channels bad %s (E-3 E3.2)" % (len(bad), len(names), bad),
                       bad_channels=bad, win=win, loader=d["info"]), open(pf(u, s, "prep.json"), "w"), indent=1, default=str)
        log("%s S%02d EXCLUDED (E-3 E3.2): %d of %d channels bad %s" % (u, s, len(bad), len(names), bad)); return
    raw.info["bads"] = list(bad)
    if bad:
        raw.interpolate_bads(reset_bads=True, method=dict(eeg="spline"), verbose=False)
    L = int(round(win * SF)); idx = np.round(tr["onset"].values * SF).astype(int)
    if idx.min() - int(SF) < 0 or idx.max() + L > raw.n_times:
        raise RuntimeError("a window or its -1.0 s baseline falls outside the recording")
    g = lambda c: raw.get_data(picks=[c])[0]
    h1, h2, v1, v2 = VIRT[u]
    vH, vV = g(h1) - g(h2), (g(v1) + g(v2)) / 2
    def feats(H, V):
        W = np.stack([np.stack([H[i:i + L] for i in idx]), np.stack([V[i:i + L] for i in idx])], axis=1)
        base = np.stack([np.array([H[i - 250:i - 125].mean() for i in idx]), np.array([V[i - 250:i - 125].mean() for i in idx])], 1)
        return eye22(W, base, SF), W
    v22, Wv = feats(vH, vV)
    extra = {"v22": v22, "interp_virtual": [c for c in VIRT[u] if c in bad]}
    if eog is not None:
        r22, Wr = feats(eog[0], eog[1])
        extra["r22"] = r22
        c = lambda a, b: float(np.corrcoef((a - a.mean(-1, keepdims=True)).ravel(), (b - b.mean(-1, keepdims=True)).ravel())[0, 1])
        extra["corr_h"], extra["corr_v"] = c(Wv[:, 0], Wr[:, 0]), c(Wv[:, 1], Wr[:, 1])
    r = raw.copy().filter(1.0, 100.0, verbose=False); r.set_eeg_reference("average", verbose=False)
    X = r.get_data(); rel = np.sort(np.linalg.eigvalsh(np.cov(X)))[::-1]; rel = rel / rel[0]; del X
    expected = len(names) - 1 - len(bad)
    mne_rank = int(mne.compute_rank(r, rank=None)["eeg"])
    gap = int(np.argmax(np.log10(np.clip(rel[:-1], 1e-30, None)) - np.log10(np.clip(rel[1:], 1e-30, None)))) + 1
    n_comp = int(min(expected, mne_rank, gap))
    ep = epochs_at(r, tr["onset"].values, -0.5, win)
    del r
    ar = make_ar(len(names)); ar.fit(ep)
    bad_ep = ar.get_reject_log(ep).bad_epochs
    fit_ep = ep[np.where(~bad_ep)[0]]
    ns = len(fit_ep) * len(fit_ep.times)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="picard", fit_params=dict(ortho=False, extended=True),
                                max_iter=ICA_MAX, random_state=42)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        ica.fit(fit_ep, verbose=False)
    warn = sorted(set(str(w.message)[:160] for w in wl if "ICA" in str(w.message) or "converge" in str(w.message).lower()))
    proba = iclabel_label_components(fit_ep, ica)
    eye = [int(i) for i in np.where(proba.argmax(axis=1) == 2)[0]]
    del ep, fit_ep
    r = raw.copy().filter(0.5, 100.0, verbose=False); r.set_eeg_reference("average", verbose=False)
    ica.apply(r, exclude=eye, verbose=False)
    meta = tr.copy(); meta["trial"] = np.arange(len(tr))
    ep = epochs_at(r, tr["onset"].values, -0.5, win, meta=meta.reset_index(drop=True))
    del r, raw
    ar = make_ar(len(names)); ar.fit(ep)
    ec, lg = ar.transform(ep, return_log=True)
    kept = ec.metadata["trial"].values.astype(int)
    per = pd.Series(tr["label"].values[kept]).value_counts()
    per_all = {k: int(per.get(k, 0)) for k in sorted(tr["label"].unique())}
    excluded = min(per_all.values()) < 5
    ec.save(pf(u, s, "clean-epo.fif"), overwrite=True)
    info = dict(unit=u, subject=s, sd_uV=sd, mains=line, ratios=ratios, bad_channels=bad, n_comp=n_comp, expected=expected,
                mne_rank=mne_rank, gap=gap, ica_iterations=int(ica.n_iter_), ica_converged=bool(ica.n_iter_ < ICA_MAX),
                ica_warnings=warn, ica_samples_per_comp2=ns / n_comp ** 2, ar1_set_aside=int(bad_ep.sum()), eye_ics=eye,
                rejected=int(lg.bad_epochs.sum()), of=len(tr), kept_per_label=per_all, excluded=bool(excluded), win=win,
                loader=d["info"])
    np.savez(pf(u, s, "eog.npz"), v22=v22, r22=extra.get("r22", np.zeros((0, 22))), corr_h=extra.get("corr_h", np.nan),
             corr_v=extra.get("corr_v", np.nan))
    tr.to_csv(pf(u, s, "trials.csv"), index=False)
    json.dump(info, open(pf(u, s, "prep.json"), "w"), indent=1, default=str)
    log("%s S%02d prep: bad channels %s | ICA %d comps (expected %d, rank %d, gap %d), %d iterations, converged %s, samples/comp^2 %.0f "
        "| eye ICs %s | autoreject removed %d of %d | min kept per class %d -> %s | virtual-site interpolated %s [%.1f min]"
        % (u, s, bad or "none", n_comp, expected, mne_rank, gap, ica.n_iter_, info["ica_converged"], info["ica_samples_per_comp2"],
           eye or "none", info["rejected"], len(tr), min(per_all.values()), "EXCLUDED (plan v3 2.3)" if excluded else "included",
           extra["interp_virtual"] or "none", (time.time() - t0) / 60))

# =====================================================================================================
# analysis
# =====================================================================================================
def folds(u, tr_k, y):
    if not STRAT[u]:
        return tr_k["group"].values.astype(int), None
    g = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y)):
        g[te] = k
    order = np.argsort(tr_k["onset"].values, kind="stable")
    c = np.zeros(len(y), int)
    for k, part in enumerate(np.array_split(order, 5)):
        c[part] = k
    return g, c

def load_clean(u, s):
    info = json.load(open(pf(u, s, "prep.json")))
    ep = mne.read_epochs(pf(u, s, "clean-epo.fif"), preload=True, verbose=False)
    ep.crop(0.0, info["win"], include_tmax=False)
    meta = ep.metadata.reset_index(drop=True)
    X = ep.get_data() * 1e6
    if X.shape[-1] != int(round(info["win"] * SF)):
        raise RuntimeError("window has %d samples" % X.shape[-1])
    return info, meta, X

def analyse(u, s):
    t0 = time.time()
    if json.load(open(pf(u, s, "prep.json"))).get("excluded"):
        log("%s S%02d excluded (plan v3 2.3 / E-3 E3.2), not analysed" % (u, s)); return
    info, meta, X = load_clean(u, s)
    if info["excluded"]:
        log("%s S%02d excluded by plan v3 2.3, not analysed" % (u, s)); return
    z = np.load(pf(u, s, "eog.npz"))
    trial = meta["trial"].values.astype(int)
    labs = sorted(meta["label"].unique()); lab_id = {l: i + 1 for i, l in enumerate(labs)}
    y = np.array([lab_id[l] for l in meta["label"].values]); classes = np.arange(1, len(labs) + 1)
    v22 = z["v22"][trial]; extra = {"vEOG22": v22}
    if u == "kara":
        extra["rEOG22"] = z["r22"][trial]
    save = {"labels": np.array(labs, dtype=object), "y": y, "trial": trial}
    if u == "kara":
        save["corr_h"], save["corr_v"] = z["corr_h"], z["corr_v"]
    F = features(X, SF)
    sel = np.ones(len(y), bool)
    if u == "gam":
        sel = (meta["said"].values != "incorrect") & (meta["said"].values != "early")
        log("gam S%02d: %d kept trials, excluded as incorrect/early %d, 'No word' kept %d" %
            (s, sel.sum(), (~sel).sum(), int((meta["said"].values[sel] == "noword").sum())))
    cnt = np.bincount(y[sel], minlength=len(classes) + 1)[1:]
    if cnt.min() < 5:
        log("%s S%02d excluded by plan v3 2.3 after error exclusion (per class %s), not analysed" % (u, s, cnt.tolist())); return
    Fs = {k: v[sel] for k, v in F.items()}
    g, c = folds(u, meta[sel], y[sel])
    groups = sorted(set(g))
    out = analyse_generic("%s S%02d primary" % (u, s), X[sel], y[sel], g, groups, SF, classes, v22[sel],
                          {k: v[sel] for k, v in extra.items()}, F=Fs)
    for k, v in out.items(): save["primary__" + k] = v
    save["primary__folds"] = g; save["primary__sel"] = sel
    if c is not None:
        try:
            out = analyse_generic("%s S%02d contiguous folds (sensitivity)" % (u, s), X[sel], y[sel], c, sorted(set(c)), SF, classes,
                                  v22[sel], {k: v[sel] for k, v in extra.items()}, F=Fs)
            for k, v in out.items(): save["contig__" + k] = v
        except RuntimeError as exc:
            log("%s S%02d contiguous-fold sensitivity not computable: %s" % (u, s, exc))
    if u == "gam":
        s2 = sel & (meta["said"].values != "noword")
        if (~s2 & sel).sum() > 0:
            yy = y[s2]
            if min(np.bincount(yy, minlength=len(classes) + 1)[1:]) < 5:
                log("gam S%02d no-word sensitivity: fewer than 5 trials in a class - not run" % s)
            else:
                g2 = meta[s2]["group"].values.astype(int)
                try:
                    out = analyse_generic("gam S%02d without 'No word' (sensitivity)" % s, X[s2], yy, g2, sorted(set(g2)), SF, classes,
                                          v22[s2], {k: v[s2] for k, v in extra.items()}, F={k: v[s2] for k, v in F.items()})
                    for k, v in out.items(): save["noword__" + k] = v
                except RuntimeError as exc:
                    log("gam S%02d no-word sensitivity not computable: %s" % (s, exc))
        else:
            log("gam S%02d: no 'No word' trials - sensitivity identical to primary" % s)
    np.savez(os.path.join(RES_DIR, "%s_s%02d.npz" % (u, s)), **save)
    log("%s S%02d saved [%.1f min]" % (u, s, (time.time() - t0) / 60))

# =====================================================================================================
# run (stage 1; stage 2 deep nets follows in a separate step)
# =====================================================================================================
for u in ONLY:
    for s in SUBJECTS[u]:
        try:
            if os.path.exists(os.path.join(RES_DIR, "%s_s%02d.npz" % (u, s))):
                continue
            if not os.path.exists(pf(u, s, "prep.json")):
                log("=== %s S%02d preprocessing ===" % (u, s)); preprocess(u, s)
            analyse(u, s)
        except Exception as exc:
            log("%s S%02d FAILED: %s\n%s" % (u, s, exc, traceback.format_exc()))
done = {u: [s for s in SUBJECTS[u] if os.path.exists(os.path.join(RES_DIR, "%s_s%02d.npz" % (u, s)))] for u in ONLY}
log("TIER 2 STAGE 1 DONE: %s" % done)
