"""TIER 2 STAGE 2 - EEGNet-8,2 and ShallowConvNet exactly as robot addendum B (plan v3 3.2, erratum E-2 E2.10).
Same cleaned epochs, same trial selection and same primary folds as stage 1 (read from the stage-1 result file).
Resumable: one result file per unit and participant; finished participants are skipped."""
import os, json, time, traceback, warnings
import numpy as np, mne, torch
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import StratifiedShuffleSplit
from braindecode import EEGClassifier
import braindecode, skorch
import braindecode.models as bm
from skorch.callbacks import EarlyStopping
from skorch.helper import predefined_split
from skorch.dataset import Dataset
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
TEST = os.environ.get("T2_TEST") == "1"
T2 = os.environ.get("T2_DIR", r"G:\PROJECTS\EEG speech\tier2")
ONLY = [u for u in os.environ.get("T2_UNITS", "kara,trad,gam,feis").split(",") if u]
PREP_DIR, RES_DIR, LOG = os.path.join(T2, "prep"), os.path.join(T2, "results"), os.path.join(T2, "tier2_log.txt")
SEEDS = [42, 43] if TEST else [42, 43, 44, 45, 46]
MAX_EPOCHS = 3 if TEST else 300
SUBJECTS = {"trad": range(1, 16), "gam": range(1, 16), "feis": range(1, 22), "kara": range(1, 15)}
VERS = {"torch": (torch.__version__.split("+")[0], "2.13.0"), "braindecode": (braindecode.__version__, "1.8.1"), "skorch": (skorch.__version__, "1.4.0")}
torch.set_num_threads(max(1, os.cpu_count() or 1))
def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + s + "\n")
bad_v = {k: v for k, v in VERS.items() if v[0] != v[1]}
if bad_v and not TEST:
    raise SystemExit("STOP: versions differ from addendum B: %s" % bad_v)
log("stage 2 start: versions %s, threads %d" % ({k: v[0] for k, v in VERS.items()}, torch.get_num_threads()))
EEGNet = getattr(bm, "EEGNet", None) or getattr(bm, "EEGNetv4")
def deep(u, s):
    t0 = time.time()
    res = np.load(os.path.join(RES_DIR, "%s_s%02d.npz" % (u, s)), allow_pickle=True)
    info = json.load(open(os.path.join(PREP_DIR, "%s_s%02d_prep.json" % (u, s))))
    ep = mne.read_epochs(os.path.join(PREP_DIR, "%s_s%02d_clean-epo.fif" % (u, s)), preload=True, verbose=False)
    ep.crop(0.0, info["win"], include_tmax=False)
    X = (ep.get_data() * 1e6).astype(np.float32)
    if not np.array_equal(ep.metadata["trial"].values.astype(int), res["trial"]):
        raise RuntimeError("trial list differs from the stage-1 result file")
    sel = res["primary__sel"]; g = res["primary__folds"]; y = res["y"][sel]; Xs = X[sel]
    n_cls = len(res["labels"]); out = {}
    for name in ("EEGNet", "ShallowConvNet"):
        accs = []
        for k in sorted(set(g)):
            tr_, te_ = g != k, g == k
            mu = Xs[tr_].mean(axis=(0, 2), keepdims=True); sd = Xs[tr_].std(axis=(0, 2), keepdims=True); sd[sd == 0] = 1
            A, B = (Xs[tr_] - mu) / sd, (Xs[te_] - mu) / sd
            ya = (y[tr_] - 1).astype(np.int64); fa = []
            for seed in SEEDS:
                torch.manual_seed(seed); np.random.seed(seed)
                vi = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=seed).split(ya, ya))[1]
                vm = np.zeros(len(ya), bool); vm[vi] = True
                if name == "EEGNet":
                    net = EEGNet(n_chans=A.shape[1], n_outputs=n_cls, n_times=A.shape[2], F1=8, D=2, kernel_length=125)
                    opt, lr = torch.optim.Adam, 0.001
                else:
                    net = bm.ShallowFBCSPNet(n_chans=A.shape[1], n_outputs=n_cls, n_times=A.shape[2], final_conv_length="auto")
                    opt, lr = torch.optim.AdamW, 0.000625
                clf = EEGClassifier(net, criterion=torch.nn.CrossEntropyLoss, optimizer=opt, optimizer__lr=lr, batch_size=32,
                                    max_epochs=MAX_EPOCHS, train_split=predefined_split(Dataset(A[vm], ya[vm])),
                                    callbacks=[("es", EarlyStopping(monitor="valid_loss", patience=30, load_best=True))],
                                    device="cpu", verbose=0, classes=list(range(n_cls)))
                clf.fit(A[~vm], ya[~vm])
                fa.append(bacc(y[te_] - 1, clf.predict(B)))
            accs.append(float(np.mean(fa)))
        out[name + "__obs"] = np.array(accs)
        log("%s S%02d %s: %.3f (folds %s) [%.1f min]" % (u, s, name, np.mean(accs), np.round(accs, 3), (time.time() - t0) / 60))
    np.savez(os.path.join(RES_DIR, "%s_s%02d_deep.npz" % (u, s)), **out)
for u in ONLY:
    for s in SUBJECTS[u]:
        if os.path.exists(os.path.join(RES_DIR, "%s_s%02d_deep.npz" % (u, s))) or not os.path.exists(os.path.join(RES_DIR, "%s_s%02d.npz" % (u, s))):
            continue
        try:
            deep(u, s)
        except Exception as exc:
            log("%s S%02d deep FAILED: %s\n%s" % (u, s, exc, traceback.format_exc()))
log("TIER 2 STAGE 2 pass finished for %s" % ONLY)
