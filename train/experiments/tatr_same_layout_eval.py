"""Same-layout tables in one document read alike: the chooser's probability is shared within
each group (same PDF, same header text), out of fold over 3 splits.
usage: ana_group.py PKL [BASE=ours1]"""
import sys, os, pickle, re
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path[:0] = [str(ROOT / "train"), str(ROOT)]
import numpy as np, lightgbm as lgb
from tatr_folds import fam
from tablefind.tatr_select import cheap_features, pair_features, parse_html

d = pickle.load(open(sys.argv[1], "rb"))
BASE = sys.argv[2] if len(sys.argv) > 2 else "ours1"
T, P = d["tables"], d["pages"]
for t in T:
    t.setdefault("s", {})
    if not t.get(BASE) and t["s"].get("run_html"):
        t[BASE] = t["run_html"]; t["s"][BASE] = t["s"]["run_html"]
T = [t for t in T if t.get(BASE)]
DS = ("brgm", "icdar", "fintabnet")
den = defaultdict(float)
for q in P:
    den[q["dataset"], q["dev"]] += q["ngt"] + q["npred"]
c = lambda t, k: (t["s"].get(k) or [0, None])[1]
lab = np.array([c(t, BASE) is not None for t in T])
base = np.array([c(t, BASE) or 0 for t in T])
y = np.array([(c(t, "tatr") if c(t, "tatr") is not None else b) - b for t, b in zip(T, base)])
X = np.array([pair_features(cheap_features(t.get("probs"), t.get("nlines", 0), t[BASE]), t.get("tatr"), t[BASE]) for t in T])


def sig(t, how):
    g = parse_html(t[BASE])
    if not g:
        return None
    first = re.sub(r"[^a-z]", "", " ".join(x[0] for x in g[0]).lower())[:40]
    nc = max(sum(x[1] for x in r) for r in g)
    if how == "head":
        return (t["pdf"], first, nc) if first else None
    if how == "cols":
        return (t["pdf"], nc, len(g[0]))
    return None


groups = np.array([fam(t["group"]) for t in T])
prm = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.9,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=4, deterministic=True)
res = defaultdict(list)
for seed in (0, 1, 2):
    ug = sorted(set(groups)); rng = np.random.RandomState(seed); rng.shuffle(ug)
    fold = {g: i % 5 for i, g in enumerate(ug)}; f = np.array([fold[g] for g in groups])
    p = np.zeros(len(T))
    for k in range(5):
        tr = (f != k) & lab
        p[f == k] = lgb.train(prm, lgb.Dataset(X[tr], (y[tr] > 0).astype(float), weight=np.abs(y[tr]) + 1e-3), 200).predict(X[f == k])
    for how in ("none", "head", "cols"):
        gk = [sig(t, how) if how != "none" else None for t in T]
        members = defaultdict(list)
        for i, g in enumerate(gk):
            if g is not None:
                members[g].append(i)
        for alpha in ((1.0,) if how == "none" else (0.0, 0.5)):
            for dev in (False, True):
                tp = defaultdict(float)
                for i, t in enumerate(T):
                    if t["dev"] != dev or not lab[i]:
                        continue
                    pi = p[i]
                    g = gk[i]
                    if g is not None and len(members[g]) >= 2:
                        pi = alpha * p[i] + (1 - alpha) * np.mean([p[j] for j in members[g]])
                    tp[t["dataset"]] += base[i] + (y[i] if pi > 0.5 else 0)
                res[(how, alpha, dev)].append([2 * tp[ds] / den[ds, dev] for ds in DS])
    if seed == 0:
        for how in ("head", "cols"):
            gk = [sig(t, how) for t in T]
            n = defaultdict(int)
            for g in gk:
                if g: n[g] += 1
            print(how, "tables in groups of 2+:", sum(v for v in n.values() if v >= 2), "of", len(T))
print(f"base = {BASE}; ours alone:", {ds: round(2 * sum(base[i] for i, t in enumerate(T) if t["dataset"] == ds and not t["dev"]) / den[ds, False], 3) for ds in DS})
for (how, alpha, dev), v in sorted(res.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
    m = np.mean(v, axis=0)
    print(f"{'dev  ' if dev else 'bench'} {how:5s} alpha {alpha}:", " ".join(f"{ds} {x:.3f}" for ds, x in zip(DS, m)),
          "   per split BRGM", " ".join(f"{r[0]:.3f}" for r in v))
