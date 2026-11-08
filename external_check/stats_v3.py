"""Plan v3 section 5-6 statistics (E-2 E2.11): S1 CORE vs chance, S2 CORE vs competitors (MOABB-style Stouffer),
S3 after virtual-EOG regression, S4 prevalence, decision rule, sensitivities, KaraOne virtual-vs-real EOG."""
import os, glob, hashlib, numpy as np, pandas as pd
from scipy.stats import norm
T2 = os.environ.get("T2_DIR", r"G:\PROJECTS\EEG speech\tier2"); RES = os.path.join(T2, "results"); ALPHA = 0.05
PLANS = {"analysis_plan_v3.txt": "39aebdb7fd1692f21167aea1badfd1eb740a15928f6d8c049d169c3fe041f30a",
         "analysis_plan_v3_erratum_E1.txt": "f48eb8710790c4ca288369561cf4b29098257f5732bd8a74e49bdc6c09925531",
         "analysis_plan_v3_erratum_E2.txt": "f84232f7f7fba9babe3cebee511cce83feecf51074d6cdfbffad2c21427c42de",
         "analysis_plan_v3_erratum_E3.txt": "6f3dc04c15099561c42e6651d0280f2ae67c960a7abb46302fe115b6eaaeaa6f",
         "analysis_plan_v3_erratum_E4.txt": "77a47424d102e04ae96e2a41b24cae8fbd121efa202d2c12364a52b7bff2f255",
         "analysis_plan_v3_erratum_E5.txt": "2e2ad05d552dbeaf8f0f7e1291bd53483bf8b2f26bf09113d7af424c2265fe82",
         "analysis_plan_v3_erratum_E6.txt": "80a8900dae2482bab0821be4e07452fda9a7108471475de87d3468a5523dbe3c"}
for fn, h in PLANS.items():
    if hashlib.sha256(open(os.path.join(T2, fn), "rb").read()).hexdigest() != h: raise SystemExit("STOP: %s changed" % fn)
print("plan v3 + E-1..E-6 verified unchanged")
CH = {"trad": 0.25, "gam": 0.25, "feis": 1 / 16, "kara": 1 / 11}
COMP = ["MDM", "LR_cov", "EEGNet", "ShallowConvNet"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
miss = [os.path.basename(f) for f in glob.glob(os.path.join(RES, "*_s[0-9][0-9].npz")) if not os.path.exists(f.replace(".npz", "_deep.npz"))]
if miss: raise SystemExit("STOP: deep-net results missing for %s - run tier2_deep.py first" % miss)

def load(u, prefix="primary__"):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "%s_s[0-9][0-9].npz" % u))):
        s = int(f[-6:-4]); z = np.load(f, allow_pickle=True); r = {}
        use = prefix if any(k.startswith(prefix) for k in z.files) else "primary__"
        for k in z.files:
            if k.startswith(use) and k.endswith(("__obs", "__null")):
                key = k[len(use):]
                r[key] = z[k].mean() if key.endswith("__obs") else z[k]
        df = f.replace(".npz", "_deep.npz")
        if prefix == "primary__" and os.path.exists(df):
            zd = np.load(df)
            for k in zd.files: r[k] = zd[k].mean()
        if r: out[s] = r
    return out

def unit_scores(prefix="primary__"):
    R = {u: load(u, prefix) for u in CH}
    U = {}; ag = {}
    for s in sorted(set(R["trad"]) | set(R["gam"])):
        parts = [R[u][s] for u in ("trad", "gam") if s in R[u]]
        keys = set.intersection(*[set(p) for p in parts])
        ag[s] = {k: np.mean([p[k] for p in parts], axis=0) for k in keys}
        ag[s]["_chance"] = 0.25
    U["Aguilera"] = ag
    for u, nm in (("feis", "FEIS"), ("kara", "KaraOne")):
        U[nm] = {s: dict(r, _chance=CH[u]) for s, r in R[u].items()}
    return U

def ztrans(p, M):
    return norm.isf(min(max(p, 1.0 / M), 1.0 - 0.5 / M))

def group_perm(U, key):
    ob = np.array([r[key + "__obs"] for r in U.values() if key + "__obs" in r])
    nl = np.array([r[key + "__null"] for r in U.values() if key + "__null" in r])
    if not len(ob): return None
    ch = np.mean([r["_chance"] for r in U.values()])
    p = (1 + np.sum(nl.mean(0) >= ob.mean())) / (1 + nl.shape[1])
    return dict(N=len(ob), mean=ob.mean(), chance=ch, minus_chance=ob.mean() - ch, p=p, z=ztrans(p, nl.shape[1] + 1), above=int((ob > ch).sum()))

def signflip_exact(d):
    n = len(d); obs = d.mean(); cnt = 0
    for a in range(0, 2 ** n, 1 << 18):
        b = np.arange(a, min(2 ** n, a + (1 << 18)), dtype=np.int64)
        S = 1 - 2 * ((b[:, None] >> np.arange(n)) & 1)
        cnt += int(np.sum((S * d[None, :]).mean(1) >= obs - 1e-12))
    return cnt / 2 ** n

def stouffer(rows):
    rows = [r for r in rows if r is not None]
    if not rows: return np.nan, np.nan
    w = np.sqrt([r["N"] for r in rows]); Z = np.sum(w * np.array([r["z"] for r in rows])) / np.sqrt(np.sum(w ** 2))
    return Z, norm.sf(Z)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj

def prevalence(U, key, n2=100000):
    ob = np.array([r[key + "__obs"] for r in U.values()]); nl = np.array([r[key + "__null"] for r in U.values()])
    N = len(ob); full = np.c_[ob[:, None], nl]; m_obs = ob.min()
    idx = np.random.default_rng(42).integers(0, full.shape[1], size=(n2, N))
    pN = (1 + np.sum(full[np.arange(N)[None, :], idx].min(axis=1) >= m_obs)) / (1 + n2)
    u, a = pN ** (1 / N), ALPHA ** (1 / N)
    return pN, ((a - u) / (1 - u) if pN <= ALPHA else np.nan)

def report(prefix, label, comps):
    U = unit_scores(prefix)
    print("\n" + "=" * 110 + "\n%s\n" % label + "=" * 110)
    print("participants per unit:", {k: len(v) for k, v in U.items()})
    out = {}
    for key, nm in (("CORE_noCR", "S1 CORE vs chance"), ("CORE_CR", "S3 CORE after virtual-EOG regression"), ("CORE_sham", "    sham regression")):
        rows = {u: group_perm(V, key) for u, V in U.items()}
        Z, p = stouffer(list(rows.values()))
        print("\n%s" % nm)
        print(pd.DataFrame({u: r for u, r in rows.items() if r}).T.to_string(float_format=lambda v: "%.4f" % v))
        print("   combined Stouffer Z %.3f, p %.4g" % (Z, p)); out[key] = p
    S2 = []
    for c in comps:
        rows, dirs = [], {}
        for u, V in U.items():
            d = np.array([r["CORE_noCR__obs"] - r[c + "__obs"] for r in V.values() if c + "__obs" in r])
            if not len(d): continue
            p = signflip_exact(d); rows.append(dict(N=len(d), z=ztrans(p, 2 ** len(d)))); dirs[u] = d.mean()
            S2.append(dict(competitor=c, unit=u, N=len(d), CORE_minus=d.mean(), p_one_sided=p, CORE_better=int((d > 0).sum())))
        Z, p = stouffer(rows)
        S2.append(dict(competitor=c, unit="COMBINED", N=sum(r["N"] for r in rows), CORE_minus=np.nan, p_one_sided=p, Z=Z,
                       all_units_positive=bool(dirs) and all(v > 0 for v in dirs.values())))
    T = pd.DataFrame(S2)
    comb = T[T.unit == "COMBINED"].copy(); comb["p_holm"] = holm(comb["p_one_sided"].values)
    T = T.merge(comb[["competitor", "p_holm"]], on="competitor", how="left"); T.loc[T.unit != "COMBINED", "p_holm"] = np.nan
    print("\nS2 CORE vs competitors (exact one-sided paired sign-flip per unit; Stouffer sqrt(N); Holm over %d)" % len(comps))
    print(T.to_string(index=False, float_format=lambda v: "%.4f" % v)); out["S2"] = T
    return U, out

U, P = report("primary__", "PRIMARY (plan v3 + E-1..E-6)", COMP)
print("\nS4 PREVALENCE (Allefeld et al. 2016)")
for u, V in U.items():
    for key in ("CORE_noCR", "CORE_CR"):
        if V and all(key + "__null" in r for r in V.values()):
            pN, g0 = prevalence(V, key); print("   %-9s %-10s p_global %.4f gamma0 %s" % (u, key, pN, "%.3f" % g0 if g0 == g0 else "not rejected"))
print("\nDESCRIPTIVE: unit means of every model")
D = []
for u, V in U.items():
    keys = sorted(set.union(*[set(k[:-5] for k in r if k.endswith("__obs")) for r in V.values()])) if V else []
    for k in keys:
        vals = [r[k + "__obs"] for r in V.values() if k + "__obs" in r]
        D.append(dict(unit=u, model=k, N=len(vals), mean=np.mean(vals), chance=np.mean([r["_chance"] for r in V.values()])))
print(pd.DataFrame(D).pivot(index="model", columns="unit", values="mean").to_string(float_format=lambda v: "%.4f" % v))
pd.DataFrame(D).to_csv(os.path.join(RES, "v3_descriptive.csv"), index=False)
T = P["S2"]; T.to_csv(os.path.join(RES, "v3_S2.csv"), index=False)
comb = T[T.unit == "COMBINED"]
a = len(comb) == 4 and bool((comb["p_holm"] < 0.05).all())
b = len(comb) == 4 and bool(comb["all_units_positive"].all())
c = P.get("CORE_CR", 1) < 0.05
print("\n=== DECISION RULE (plan v3 section 6) ===")
print("(a) Holm-adjusted combined p < 0.05 against all 4 competitors: %s" % a)
print("(b) CORE minus competitor positive in every unit:              %s" % b)
print("(c) S3 combined p < 0.05 after virtual-EOG regression:         %s" % c)
print("CORE WINS (exploratory): %s" % (a and b and c))
report("contig__", "SENSITIVITY: contiguous folds (CORE, MDM, LR_cov; gamified keeps maze folds)", ["MDM", "LR_cov"])
report("noword__", "SENSITIVITY: gamified without 'No word' trials (everything else: primary)", ["MDM", "LR_cov"])
K = load("kara")
V = pd.DataFrame([dict(P=s, corr_H=float(np.load(os.path.join(RES, "kara_s%02d.npz" % s))["corr_h"]), corr_V=float(np.load(os.path.join(RES, "kara_s%02d.npz" % s))["corr_v"]),
                       vEOG22=r.get("vEOG22__obs"), rEOG22=r.get("rEOG22__obs"), CORE=r.get("CORE_noCR__obs"), CORE_CR=r.get("CORE_CR__obs")) for s, r in K.items()])
print("\nKaraOne virtual vs real EOG (plan v3 5.6)"); print(V.to_string(index=False, float_format=lambda v: "%.3f" % v))
V.to_csv(os.path.join(RES, "v3_kara_eog.csv"), index=False)
