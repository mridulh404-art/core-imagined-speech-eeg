"""PLAN v4 (sha256 edae2faf...b368) + erratum E4-1: confirmatory test of frozen CORE v2 on BCI Competition 2020 Track 3.
V4_STAGE=1 : per participant preprocessing (plan v3 + v4 section 3), CORE v1/v2 (all regressions), MDM, LR_cov, controls,
             1000 within-group label permutations; sensitivity (stratified 5-fold, observed only).
V4_STAGE=2 : EEGNet-8,2 and ShallowConvNet (addendum B) on the primary split.
V4_STAGE=3 : statistics (plan v4 section 6), run once.
Resumable per participant. Stops on any hash / version mismatch."""
import os, re, json, time, glob, hashlib, warnings, traceback
import numpy as np, pandas as pd, mne, pywt
from scipy.signal import welch
from scipy.signal.windows import dpss
from scipy.stats import norm
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
import logging; logging.getLogger("pyprep").setLevel(logging.ERROR)
TEST = os.environ.get("V4_TEST") == "1"
STAGE = os.environ.get("V4_STAGE", "1")
ROOT = os.environ.get("DEV_DIR", r"G:\PROJECTS\EEG speech")
B = os.environ.get("V4_DIR", os.path.join(ROOT, "plan_v4"))
DATA, OUT = os.path.join(B, "data"), os.path.join(B, "results")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(B, "v4_log.txt")
N_PERM, SEED, SF, SF0, NS0 = (5 if TEST else 1000), 42, 250.0, 256.0, 795
ICA_MAX = 300 if TEST else 3000
SUBJ = [1, 2] if TEST else list(range(1, 16))
LABELS = ["Hello", "Help me", "Stop", "Thank you", "Yes"]
CHANCE = 0.2
SHA = {"plan_v4/analysis_plan_v4.txt": "edae2faf7de1f13e361f2a3f77d2bba12b456e31901da81f8ccb35c6216ab368",
       "plan_v4/analysis_plan_v4_erratum_E4-1.txt": "4b714d048268e677f8d751e09c5c94e5b3b8f2d9e4ca99034885c71db7230612",
       "core_v2_freeze.txt": "016d95e3fb2cc238830e28e7687f4e561416eecb170a56f58f3d001d81a2bc51",
       "dev_v2.py": "96717ff748daa4c8982bcd1c2d3b9741f93d8cd4009eb1c9b0c8f65fa51aba67"}

def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + s + "\n")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

if not TEST:
    for rel, h in SHA.items():
        if sha(os.path.join(ROOT, *rel.split("/"))) != h: raise SystemExit("STOP: %s changed (expected %s)" % (rel, h[:16]))
    if not os.path.exists(os.path.join(B, "download_verified.txt")): raise SystemExit("STOP: download not verified")
MANIFEST = {}
for l in open(os.path.join(B, "analysis_plan_v4.txt"), encoding="utf-8").read().split("APPENDIX A")[1].splitlines()[1:]:
    p = l.split()
    if len(p) >= 3 and len(p[0]) == 64 and p[2].endswith(".edf"): MANIFEST[p[2]] = p[0]

# ---------------- frozen CORE code (dev_v2.py, hash-verified, executed - not copied) ----------------
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM
src = open(os.path.join(ROOT, "dev_v2.py"), encoding="utf-8-sig").read()
NS = dict(np=np, mne=mne, pywt=pywt, dpss=dpss, LDA=LDA, LogisticRegression=LogisticRegression, StratifiedKFold=StratifiedKFold,
          TangentSpace=TangentSpace, time=time, os=os, OUT=OUT)
exec(src[src.index("BANDS = {"):src.index("VARIANTS = list(")], NS)
features, building_matrices, predict, CORE, zs = NS["features"], NS["building_matrices"], NS["predict"], NS["CORE"], NS["zs"]

# ---------------- plan v3 helper code (verbatim) ----------------
XB = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (55, 100)]
CRIT = ("bad_by_nan", "bad_by_flat", "bad_by_deviation", "bad_by_hf_noise", "bad_by_correlation", "bad_by_SNR", "bad_by_dropout", "bad_by_ransac")
def exg_features(X, sf):
    T = X.shape[-1]; tap = dpss(T, 2.0, 3); fr = np.fft.rfftfreq(T, 1 / sf)
    S = (np.abs(np.fft.rfft((X - X.mean(-1, keepdims=True))[:, None] * tap[None, :, None, :], axis=-1)) ** 2).mean(axis=1)
    return np.concatenate([np.log(S[:, :, (fr >= lo) & (fr < hi)].mean(axis=2)) for lo, hi in XB] + [np.log(X.var(axis=-1))], axis=1)
def eye22(W, base, sf):
    sg = np.concatenate([(seg.mean(axis=-1) - base) for seg in np.array_split(W, 4, axis=-1)], axis=1) * 1e6
    return np.concatenate([sg, exg_features(W, sf)], axis=1)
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
POS = {k.upper(): v for k, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()}
def set_positions(raw):
    raw.set_montage(mne.channels.make_dig_montage(ch_pos={c: POS[c.upper()] for c in raw.ch_names}, coord_frame="head"))

# ---------------- plan v4 section 3: per-epoch filtering (no filter crosses an epoch join) ----------------
def efilt(E, sf, lo, hi): return mne.filter.filter_data(E.astype(np.float64), sf, lo, hi, pad="reflect_limited", verbose=False)
def enotch(E, sf, fr): return mne.filter.notch_filter(E.astype(np.float64), sf, fr, pad="reflect_limited", verbose=False)
def eresample(E): return mne.filter.resample(E.astype(np.float64), up=SF, down=SF0, axis=-1, verbose=False)
def as_raw(E, info): return mne.io.RawArray(np.concatenate(list(E), axis=1), info, verbose=False)
def as_epochs(E, info, meta=None):
    return mne.EpochsArray(E, info, tmin=0.0, metadata=meta, baseline=None, verbose=False)
EMG_CH = ["FT9", "FT10", "T7", "T8", "TP9", "TP10"]
def vemg12(E, chs, sf):
    T = E.shape[-1]; tap = dpss(T, 2.0, 3); fr = np.fft.rfftfreq(T, 1 / sf)
    X = E[:, [chs.index(c) for c in EMG_CH]]
    S = (np.abs(np.fft.rfft(X[:, None] * tap[None, :, None, :], axis=-1)) ** 2).mean(axis=1)
    return np.concatenate([np.log(S[:, :, (fr >= lo) & (fr < hi)].mean(axis=2)) for lo, hi in ((30, 45), (55, 100))], axis=1)

def pf(s, n): return os.path.join(OUT, "s%02d_%s" % (s, n))

PADS = []
def load(s):
    E, lab, run = [], [], []; PADS.clear()
    for r in range(3):
        rel = "sub-%02d/eeg/sub-%02d_task-imaginedSpeech_run-%02d_%s" % (s, s, r, "%s")
        fe = os.path.join(DATA, *(rel % "eeg.edf").split("/"))
        if not TEST and sha(fe) != MANIFEST[rel % "eeg.edf"]: raise RuntimeError("EDF SHA differs from Appendix A: %s" % fe)
        raw = mne.io.read_raw_edf(fe, preload=True, verbose=False)
        ev = pd.read_csv(os.path.join(DATA, *(rel % "events.tsv").split("/")), sep="\t", encoding="utf-8-sig")
        chs = pd.read_csv(os.path.join(DATA, *(rel % "channels.tsv").split("/")), sep="\t", encoding="utf-8-sig")["name"].tolist()
        if raw.ch_names != chs: raise RuntimeError("channel names differ from channels.tsv")
        if raw.info["sfreq"] != SF0: raise RuntimeError("sampling rate %s" % raw.info["sfreq"])
        extra = raw.n_times - NS0 * len(ev)                                           # EDF export pads the last data record
        if not (0 <= extra < SF0) or not np.allclose(ev["onset"].values, np.arange(len(ev)) * NS0 / SF0):
            raise RuntimeError("recording is not %d back-to-back epochs of %d samples (+ < 1 s EDF padding)" % (len(ev), NS0))
        PADS.append(int(extra))
        if set(ev["trial_type"]) - set(LABELS): raise RuntimeError("unknown labels %s" % (set(ev["trial_type"]) - set(LABELS)))
        X = raw.get_data()[:, :NS0 * len(ev)]; E.append(X.reshape(len(chs), len(ev), NS0).transpose(1, 0, 2))
        lab += list(ev["trial_type"]); run += [r] * len(ev)
    E = np.concatenate(E); lab = np.array(lab); run = np.array(run)
    if TEST is False and (len(E) != 400 or not all((lab == c).sum() == 80 for c in LABELS)): raise RuntimeError("not 400 trials / 80 per class")
    return E, lab, run, chs

def join_check(E):
    d_in = np.median(np.abs(np.diff(E, axis=-1)))
    d_j = np.median(np.abs(E[1:, :, 0] - E[:-1, :, -1]))
    fq, P = welch(E, SF0, nperseg=E.shape[-1], axis=-1); P = P.mean(axis=(0, 1))
    tot = P[(fq >= 0.5) & (fq <= 100)].sum()
    return dict(join_step_ratio=float(d_j / d_in), rel_power_0p5_2Hz=float(P[(fq >= 0.5) & (fq < 2)].sum() / tot),
                rel_power_45_100Hz=float(P[(fq >= 45) & (fq <= 100)].sum() / tot))

def make_ar(n_ch):
    from autoreject import AutoReject
    return AutoReject(n_interpolate=np.array([k for k in (1, 4, 8, 16) if k < n_ch]), consensus=np.linspace(0, 1, 11),
                      random_state=42, n_jobs=1, verbose=False)

def preprocess(s):
    from pyprep.reference import Reference
    from pyprep.find_noisy_channels import NoisyChannels
    from mne_icalabel.iclabel import iclabel_label_components
    NoisyChannels.find_bad_by_PSD = lambda self, *a, **k: None                          # PSD criterion off (plan v3)
    t0 = time.time()
    E, lab, run, chs = load(s); jc = join_check(E); jc["edf_padding_samples_dropped"] = list(PADS)
    info0 = mne.create_info(chs, SF0, "eeg")
    # unit check (plan v3, per-epoch 1 Hz high-pass on the epochs covering 50-80 s)
    i0, i1 = int(50 / (NS0 / SF0)), int(80 / (NS0 / SF0))
    sd = float(np.median(efilt(E[i0:i1], SF0, 1.0, None).transpose(1, 0, 2).reshape(len(chs), -1).std(axis=1)) * 1e6)
    if not (1.0 < sd < 200.0): raise RuntimeError("median EEG SD %.2f uV - units not as planned" % sd)
    line, ratios = mains(as_raw(E, info0))
    if line: E = enotch(E, SF0, line)
    E = eresample(E)
    if E.shape[-1] != 776: raise RuntimeError("resampled epoch has %d samples, plan says 776" % E.shape[-1])
    info = mne.create_info(chs, SF, "eeg"); raw = as_raw(E, info); set_positions(raw); info = raw.info
    names = list(raw.ch_names)
    ref = Reference(raw.copy(), {"ref_chs": names, "reref_chs": names}, ransac=False, random_state=42)
    try:
        ref.perform_reference()
    except ValueError as exc:
        if "TooManyBad" not in str(exc): raise
        json.dump(dict(subject=s, excluded=True, reason="robust reference failed (E-6): %s" % str(exc)[:120], join_check=jc),
                  open(pf(s, "prep.json"), "w"), indent=1); log("S%02d EXCLUDED (E-6)" % s); return
    raw._data -= np.asarray(ref.reference_signal).reshape(-1)[None, :]
    nd = NoisyChannels(raw, do_detrend=True, random_state=42); nd.find_all_bads(ransac=False, channel_wise=False)
    bd = nd.get_bads(as_dict=True); bad = sorted(set(str(c) for c in sum((list(bd.get(k, [])) for k in CRIT), [])))
    if len(bad) > len(names) // 4:
        json.dump(dict(subject=s, excluded=True, reason="%d of %d channels bad (E-3 E3.2)" % (len(bad), len(names)), bad_channels=bad,
                       join_check=jc), open(pf(s, "prep.json"), "w"), indent=1); log("S%02d EXCLUDED (E-3 E3.2): %s" % (s, bad)); return
    raw.info["bads"] = list(bad)
    if bad: raw.interpolate_bads(reset_bads=True, method=dict(eeg="spline"), verbose=False)
    S1 = raw.get_data().reshape(len(names), len(E), 776).transpose(1, 0, 2)                # stage-1 epochs
    g = lambda c: S1[:, names.index(c)]
    W = np.stack([g("F8") - g("F7"), (g("Fp1") + g("Fp2")) / 2], axis=1)
    v22 = eye22(W, W.mean(-1), SF)                                                     # plan v4 5.1: baseline = epoch mean
    # ICA (plan v3 rule) on per-epoch 1-100 Hz, average reference
    R = efilt(S1, SF, 1.0, 100.0); R = R - R.mean(axis=1, keepdims=True)
    X = np.concatenate(list(R), axis=1); rel = np.sort(np.linalg.eigvalsh(np.cov(X)))[::-1]; rel = rel / rel[0]; del X
    expected = len(names) - 1 - len(bad)
    ep = as_epochs(R, info); ep.set_eeg_reference("average", verbose=False)
    mne_rank = int(mne.compute_rank(ep, rank=None)["eeg"])
    gap = int(np.argmax(np.log10(np.clip(rel[:-1], 1e-30, None)) - np.log10(np.clip(rel[1:], 1e-30, None)))) + 1
    n_comp = int(min(expected, mne_rank, gap))
    ar = make_ar(len(names)); ar.fit(ep); bad_ep = ar.get_reject_log(ep).bad_epochs
    fit_ep = ep[np.where(~bad_ep)[0]]
    ica = mne.preprocessing.ICA(n_components=n_comp, method="picard", fit_params=dict(ortho=False, extended=True), max_iter=ICA_MAX, random_state=42)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); ica.fit(fit_ep, verbose=False)
    warn = sorted(set(str(w.message)[:160] for w in wl if "ICA" in str(w.message) or "converge" in str(w.message).lower()))
    eye = [int(i) for i in np.where(iclabel_label_components(fit_ep, ica).argmax(axis=1) == 2)[0]]
    del ep, fit_ep, R
    # analysis epochs: per-epoch 0.5-100 Hz, average reference, eye ICs removed, autoreject
    A = efilt(S1, SF, 0.5, 100.0); A = A - A.mean(axis=1, keepdims=True)
    meta = pd.DataFrame(dict(trial=np.arange(len(A)), label=lab, run=run))
    ep = as_epochs(A, info, meta); ep.set_eeg_reference("average", verbose=False); ica.apply(ep, exclude=eye, verbose=False)
    ar = make_ar(len(names)); ar.fit(ep); ec, lg = ar.transform(ep, return_log=True)
    kept = ec.metadata["trial"].values.astype(int)
    per = {c: int((lab[kept] == c).sum()) for c in LABELS}
    per_test = {c: int(((lab[kept] == c) & (run[kept] > 0)).sum()) for c in LABELS}
    excl = min(per.values()) < 5; excl_primary = excl or min(per_test.values()) < 5
    ec.save(pf(s, "clean-epo.fif"), overwrite=True)
    np.savez(pf(s, "eog.npz"), v22=v22)
    info_d = dict(subject=s, excluded=bool(excl), excluded_primary=bool(excl_primary), sd_uV=sd, mains=line, ratios=ratios, bad_channels=bad,
                  n_comp=n_comp, expected=expected, mne_rank=mne_rank, gap=gap, ica_iterations=int(ica.n_iter_),
                  ica_converged=bool(ica.n_iter_ < ICA_MAX), ica_warnings=warn, ar1_set_aside=int(bad_ep.sum()), eye_ics=eye,
                  rejected=int(lg.bad_epochs.sum()), of=len(A), kept_per_label=per, kept_per_label_test=per_test, join_check=jc)
    json.dump(info_d, open(pf(s, "prep.json"), "w"), indent=1, default=str)
    log("S%02d prep: SD %.1f uV | mains %s (ratios %s) | bad %s | ICA %d comps, %d it, eye ICs %s | autoreject removed %d/%d | min per class %d, "
        "test %d -> %s | join step ratio %.2f, rel power 0.5-2 Hz %.3f, 45-100 Hz %.3f [%.1f min]"
        % (s, sd, line or "none", {k: round(v, 1) for k, v in ratios.items()}, bad or "none", n_comp, ica.n_iter_, eye or "none",
           info_d["rejected"], len(A), min(per.values()), min(per_test.values()),
           "EXCLUDED" if excl else ("excluded from primary" if excl_primary else "included"), jc["join_step_ratio"],
           jc["rel_power_0p5_2Hz"], jc["rel_power_45_100Hz"], (time.time() - t0) / 60))

def load_clean(s):
    ep = mne.read_epochs(pf(s, "clean-epo.fif"), preload=True, verbose=False)
    meta = ep.metadata.reset_index(drop=True); trial = meta["trial"].values.astype(int)
    y = np.array([LABELS.index(l) + 1 for l in meta["label"]]); X = ep.get_data() * 1e6
    return ep, meta, trial, y, X

def analyse(s):
    t0 = time.time()
    info = json.load(open(pf(s, "prep.json")))
    if info.get("excluded") or info.get("excluded_primary"):
        log("S%02d not analysed (%s)" % (s, info.get("reason", "fewer than 5 trials per class")));  return
    ep, meta, trial, y, Xu = load_clean(s)
    CE = np.load(pf(s, "eog.npz"))["v22"][trial]; CM = vemg12(ep.get_data(), ep.ch_names, SF)
    CONF = {"CR": np.c_[CE, CM], "CR_eog": CE, "CR_emg": CM}
    classes = np.arange(1, 6); F = features(Xu, SF)
    def split_sets(grp, groups, test_groups):
        P = []
        for k in test_groups:
            tr_, te_ = grp != k, grp == k
            srng = np.random.default_rng(SEED + 1000 * int(k)); Cs = CONF["CR"].copy()
            for kk in groups:
                ix = np.where(grp == kk)[0]; Cs[ix] = CONF["CR"][srng.permutation(ix)]
            M = {"noCR": building_matrices(F, tr_, te_, CONF["CR"], False), "sham": building_matrices(F, tr_, te_, Cs, True)}
            for c in ("CR", "CR_eog", "CR_emg"): M[c] = building_matrices(F, tr_, te_, CONF[c], True)
            ctl = {"vEOG22": zs(CE[tr_], CE[te_]), "vEMG12": zs(CM[tr_], CM[te_])}
            P.append((tr_, te_, M, ctl))
        return P
    def score(P, yv, with_ctl=True):
        o = {}
        for tr_, te_, M, ctl in P:
            for t_, MM in M.items():
                for nm, clf in (("CORE2", "sLDA"), ("CORE1", "NM")):
                    o.setdefault("%s_%s" % (nm, t_), []).append(bacc(yv[te_], predict(MM, yv[tr_], classes, CORE, clf, "EQ", 0)))
            if with_ctl:
                for nm, (A, Bm) in ctl.items():
                    o.setdefault(nm, []).append(bacc(yv[te_], LogisticRegression(max_iter=2000).fit(A, yv[tr_]).predict(Bm)))
        return o
    def competitors(grp, test_groups):
        o = {}
        for k in test_groups:
            tr_, te_ = grp != k, grp == k
            o.setdefault("MDM", []).append(bacc(y[te_], MDM(metric="riemann").fit(F["cov"][tr_], y[tr_]).predict(F["cov"][te_])))
            ts = TangentSpace(metric="riemann").fit(F["cov"][tr_]); A, Bm = zs(ts.transform(F["cov"][tr_]), ts.transform(F["cov"][te_]))
            o.setdefault("LR_cov", []).append(bacc(y[te_], LogisticRegression(max_iter=2000).fit(A, y[tr_]).predict(Bm)))
        return o
    save = dict(y=y, trial=trial, run=meta["run"].values)
    g = (meta["run"].values > 0).astype(int)                                           # primary: 0 = run-00 (train), 1 = runs 01+02 (test)
    for c in classes:
        if (y[g == 0] == c).sum() == 0: raise RuntimeError("training set without class %d" % c)
    P = split_sets(g, [0, 1], [1]); obs = score(P, y); obs.update(competitors(g, [1]))
    rng = np.random.default_rng(SEED); null = {k: [] for k in obs if k not in ("MDM", "LR_cov")}
    for it in range(N_PERM):
        yp = y.copy()
        for k in (0, 1):
            ix = np.where(g == k)[0]; yp[ix] = y[rng.permutation(ix)]
        r = score(P, yp)
        for k in null: null[k].append(np.mean(r[k]))
        if (it + 1) % 100 == 0: print("    S%02d permutations %d/%d [%.1f min]" % (s, it + 1, N_PERM, (time.time() - t0) / 60), flush=True)
    for k, v in obs.items():
        save["primary__%s__obs" % k] = np.array(v)
        if k in null: save["primary__%s__null" % k] = np.array(null[k])
    # sensitivity 4.2: stratified 5-fold over all trials, observed only
    gs = np.zeros(len(y), int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y)): gs[te] = k
    o = score(split_sets(gs, range(5), range(5)), y); o.update(competitors(gs, range(5)))
    for k, v in o.items(): save["strat5__%s__obs" % k] = np.array(v)
    np.savez(pf(s, "res.npz"), **save)
    pv = lambda k: (1 + np.sum(np.array(null[k]) >= np.mean(obs[k]))) / (1 + N_PERM)
    log("S%02d primary: CORE v2 %.3f / after eye+muscle reg %.3f (p %.4f) / eye only %.3f / muscle only %.3f / sham %.3f | CORE v1 %.3f / %.3f | "
        "MDM %.3f | LR_cov %.3f | vEOG22 %.3f | vEMG12 %.3f | 5-fold CORE v2 %.3f [%.1f min]"
        % (s, np.mean(obs["CORE2_noCR"]), np.mean(obs["CORE2_CR"]), pv("CORE2_CR"), np.mean(obs["CORE2_CR_eog"]), np.mean(obs["CORE2_CR_emg"]),
           np.mean(obs["CORE2_sham"]), np.mean(obs["CORE1_noCR"]), np.mean(obs["CORE1_CR"]), np.mean(obs["MDM"]), np.mean(obs["LR_cov"]),
           np.mean(obs["vEOG22"]), np.mean(obs["vEMG12"]), np.mean(o["CORE2_noCR"]), (time.time() - t0) / 60))

def deep(s):
    import torch, braindecode, skorch
    import braindecode.models as bm
    from braindecode import EEGClassifier
    from skorch.callbacks import EarlyStopping
    from skorch.helper import predefined_split
    from skorch.dataset import Dataset
    t0 = time.time()
    ep, meta, trial, y, X = load_clean(s); X = X.astype(np.float32)
    g = (meta["run"].values > 0).astype(int); tr_, te_ = g == 0, g == 1
    mu = X[tr_].mean(axis=(0, 2), keepdims=True); sd = X[tr_].std(axis=(0, 2), keepdims=True); sd[sd == 0] = 1
    A, Bm = (X[tr_] - mu) / sd, (X[te_] - mu) / sd; ya = (y[tr_] - 1).astype(np.int64)
    EEGNet = getattr(bm, "EEGNet", None) or getattr(bm, "EEGNetv4"); out = {}
    for name in ("EEGNet", "ShallowConvNet"):
        fa = []
        for seed in ([42, 43] if TEST else [42, 43, 44, 45, 46]):
            torch.manual_seed(seed); np.random.seed(seed)
            vi = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(ya, ya))[1]; vm = np.zeros(len(ya), bool); vm[vi] = True
            if name == "EEGNet":
                net = EEGNet(n_chans=A.shape[1], n_outputs=5, n_times=A.shape[2], F1=8, D=2, kernel_length=125); opt, lr = torch.optim.Adam, 0.001
            else:
                net = bm.ShallowFBCSPNet(n_chans=A.shape[1], n_outputs=5, n_times=A.shape[2], final_conv_length="auto"); opt, lr = torch.optim.AdamW, 0.000625
            clf = EEGClassifier(net, criterion=torch.nn.CrossEntropyLoss, optimizer=opt, optimizer__lr=lr, batch_size=32,
                                max_epochs=3 if TEST else 300, train_split=predefined_split(Dataset(A[vm], ya[vm])),
                                callbacks=[("es", EarlyStopping(monitor="valid_loss", patience=30, load_best=True))],
                                device="cpu", verbose=0, classes=list(range(5)))
            clf.fit(A[~vm], ya[~vm]); fa.append(bacc(y[te_] - 1, clf.predict(Bm)))
        out["primary__%s__obs" % name] = np.array([np.mean(fa)])
        log("S%02d %s: %.3f (seeds %s) [%.1f min]" % (s, name, np.mean(fa), np.round(fa, 3), (time.time() - t0) / 60))
    np.savez(pf(s, "deep.npz"), **out)

# ---------------- statistics (plan v3 functions, plan v4 section 6) ----------------
def signflip_exact(d):
    n = len(d); obs = d.mean(); cnt = 0; tot = 0; idx = np.arange(2 ** n, dtype=np.int64)
    for a in range(0, 2 ** n, 1 << 18):
        b = idx[a:a + (1 << 18)]; S = 1 - 2 * ((b[:, None] >> np.arange(n)) & 1)
        m = (S * d[None, :]).mean(1); cnt += int(np.sum(m >= obs - 1e-12)); tot += len(m)
    return cnt / tot
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj
def group_perm(R, key):
    ob = np.array([r["primary__%s__obs" % key].mean() for r in R]); nl = np.array([r["primary__%s__null" % key] for r in R])
    return ob.mean(), (1 + np.sum(nl.mean(0) >= ob.mean())) / (1 + nl.shape[1]), int((ob > CHANCE).sum())
def prevalence(R, key, n2=100000, alpha=0.05):
    ob = np.array([r["primary__%s__obs" % key].mean() for r in R]); nl = np.array([r["primary__%s__null" % key] for r in R])
    N = len(ob); full = np.c_[ob[:, None], nl]
    idx = np.random.default_rng(42).integers(0, full.shape[1], size=(n2, N))
    pN = (1 + np.sum(full[np.arange(N)[None, :], idx].min(axis=1) >= ob.min())) / (1 + n2)
    u, a = pN ** (1 / N), alpha ** (1 / N)
    return pN, ((a - u) / (1 - u) if pN <= alpha else np.nan)

def stats():
    R, ids = [], []
    for s in SUBJ:
        if not os.path.exists(pf(s, "res.npz")): continue
        z = dict(np.load(pf(s, "res.npz")))
        if not os.path.exists(pf(s, "deep.npz")): raise SystemExit("STOP: deep-net results missing for S%02d" % s)
        z.update(dict(np.load(pf(s, "deep.npz")))); R.append(z); ids.append(s)
    N = len(R); pd.set_option("display.width", 220)
    print("\n" + "=" * 100 + "\nPLAN v4 CONFIRMATORY RESULT  (N = %d analysed: %s)\n" % (N, ids) + "=" * 100)
    m, p1, ab = group_perm(R, "CORE2_CR")
    H1 = p1 < 0.05
    print("H1 CORE v2 after eye+muscle regression vs chance: mean %.4f (chance 0.20), %d/%d above, group permutation p = %.4f -> %s"
          % (m, ab, N, p1, "REJECTED (above chance)" if H1 else "not rejected"))
    d2 = np.array([r["primary__CORE2_CR__obs"].mean() - r["primary__CORE1_CR__obs"].mean() for r in R]); p2 = signflip_exact(d2)
    H2 = H1 and p2 < 0.05
    print("H2 CORE v2 minus CORE v1 (after regression): mean %+.4f, %d/%d positive, exact sign-flip p = %.4f -> %s"
          % (d2.mean(), (d2 > 0).sum(), N, p2, ("REJECTED" if p2 < 0.05 else "not rejected") if H1 else "not tested (H1 not rejected)"))
    rows = []
    for c in ("MDM", "LR_cov", "EEGNet", "ShallowConvNet"):
        d = np.array([r["primary__CORE2_noCR__obs"].mean() - r["primary__%s__obs" % c].mean() for r in R])
        rows.append(dict(competitor=c, CORE2_minus=d.mean(), CORE2_better=int((d > 0).sum()), p_one_sided=signflip_exact(d)))
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p_one_sided.values)
    H3 = H2 and bool(((T.p_holm < 0.05) & (T.CORE2_minus > 0)).all())
    print("H3 CORE v2 (no regression) vs competitors, exact sign-flip, Holm over 4%s:" % ("" if H2 else "  [NOT TESTED - H2 not rejected; shown descriptively]"))
    print(T.to_string(index=False, float_format=lambda v: "%.4f" % v))
    print("\nDECISION (plan v4 6.5): CORE v2 confirmed above chance: %s | better than CORE v1: %s | CORE v2 wins: %s" % (H1, H2, H3))
    print("\nPREVALENCE (Allefeld 2016, reported only)")
    for k in ("CORE2_noCR", "CORE2_CR"):
        pN, g0 = prevalence(R, k); print("   %-11s p_global %.4f gamma0 %s" % (k, pN, "%.3f" % g0 if g0 == g0 else "not rejected"))
    print("\nDESCRIPTIVE (mean balanced accuracy, chance 0.20): primary split | stratified 5-fold sensitivity")
    keys = sorted(set(k.split("__")[1] for k in R[0] if k.startswith("primary__") and k.endswith("__obs")))
    D = pd.DataFrame([dict(model=k, primary=np.mean([r["primary__%s__obs" % k].mean() for r in R]),
                           above=int(sum(r["primary__%s__obs" % k].mean() > CHANCE for r in R)),
                           strat5=np.mean([r["strat5__%s__obs" % k].mean() for r in R]) if "strat5__%s__obs" % k in R[0] else np.nan) for k in keys])
    print(D.to_string(index=False, float_format=lambda v: "%.4f" % v))
    J = pd.DataFrame([dict(S=s, **json.load(open(pf(s, "prep.json")))["join_check"]) for s in SUBJ if os.path.exists(pf(s, "prep.json"))])
    print("\nJOIN CHECK (plan v4 3.7, label-free)"); print(J.to_string(index=False, float_format=lambda v: "%.3f" % v))
    T.to_csv(os.path.join(OUT, "v4_H3.csv"), index=False); D.to_csv(os.path.join(OUT, "v4_descriptive.csv"), index=False)
    pd.DataFrame(dict(S=ids, d_v2_minus_v1=d2)).to_csv(os.path.join(OUT, "v4_H2.csv"), index=False)

# ---------------- run ----------------
import mne_icalabel, autoreject, pyprep
VERS = {"mne": (mne.__version__, "1.12.1"), "pyprep": (pyprep.__version__, "0.9.0"), "mne_icalabel": (mne_icalabel.__version__, "0.10.0"),
        "autoreject": (autoreject.__version__, "0.5.1")}
if STAGE == "2":
    import torch, braindecode, skorch
    VERS.update({"torch": (torch.__version__.split("+")[0], "2.13.0"), "braindecode": (braindecode.__version__, "1.8.1"), "skorch": (skorch.__version__, "1.4.0")})
bad_v = {k: v for k, v in VERS.items() if v[0] != v[1]}
if bad_v and not TEST: raise SystemExit("STOP: versions differ from plan: %s" % bad_v)
log("plan v4 stage %s start (versions verified%s) | code sha256 %s" % (STAGE, ", TEST MODE" if TEST else "", sha(os.path.abspath(__file__))))
if STAGE == "1":
    for s in SUBJ:
        if os.path.exists(pf(s, "res.npz")) or (os.path.exists(pf(s, "prep.json")) and json.load(open(pf(s, "prep.json"))).get("excluded")): continue
        try:
            if not os.path.exists(pf(s, "clean-epo.fif")) and not os.path.exists(pf(s, "prep.json")): preprocess(s)
            analyse(s)
        except Exception as exc:
            log("S%02d FAILED: %s\n%s" % (s, exc, traceback.format_exc())); raise SystemExit("STOP at S%02d - paste this output" % s)
elif STAGE == "2":
    for s in SUBJ:
        if os.path.exists(pf(s, "res.npz")) and not os.path.exists(pf(s, "deep.npz")): deep(s)
elif STAGE == "3":
    stats()
log("plan v4 stage %s finished" % STAGE)
