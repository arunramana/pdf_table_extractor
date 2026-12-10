"""Chooser trained with the extra BRGM tables (Docling as the answer key) added to every
training fold; scored out of fold on the benchmark tables, 3 fold splits.
usage: ana_extra.py BENCH.pkl AGREE.pkl"""
import sys, os, pickle
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path[:0] = [str(ROOT / "train"), str(ROOT)]
import numpy as np, lightgbm as lgb
from tatr_folds import fam
from tablefind.tatr_select import cheap_features, pair_features

d = pickle.load(open(sys.argv[1], "rb")); T, P = d["tables"], d["pages"]
for t in T:
    t.setdefault("s", {})
    if not t.get("ours1") and t["s"].get("run_html"):
        t["ours1"] = t["run_html"]; t["s"]["ours1"] = t["s"]["run_html"]
T = [t for t in T if t.get("ours1")]
DS = ("brgm", "icdar", "fintabnet")
den = defaultdict(float)
for q in P:
    den[q["dataset"], q["dev"]] += q["ngt"] + q["npred"]
c = lambda t, k: (t["s"].get(k) or [0, None])[1]
lab = np.array([c(t, "ours1") is not None for t in T])
base = np.array([c(t, "ours1") or 0 for t in T])
y = np.array([(c(t, "tatr") if c(t, "tatr") is not None else b) - b for t, b in zip(T, base)])
X1 = np.array([cheap_features(t.get("probs"), t.get("nlines", 0), t["ours1"]) for t in T])
X = np.array([pair_features(x, t.get("tatr"), t["ours1"]) for x, t in zip(X1, T)])
groups = np.array([fam(t["group"]) for t in T])

E = [r for r in pickle.load(open(sys.argv[2], "rb")) if r.get("s_ours") and r.get("s_tatr")]
eo = np.array([r["s_ours"][1] for r in E]); et = np.array([r["s_tatr"][1] for r in E])
EX1 = np.array([cheap_features(r["probs"], r["nlines"], r["ours"]) for r in E])
EX = np.array([pair_features(x, r["tatr"], r["ours"]) for x, r in zip(EX1, E)])
ey = et - eo
sets = {"none": np.zeros(len(E), bool), "agree>=0.95": (np.maximum(eo, et) >= 0.95), "all": np.ones(len(E), bool)}
prm = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.9,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=4, deterministic=True)
preg = dict(prm, objective="regression")
res = defaultdict(list)
for seed in (0, 1, 2):
    ug = sorted(set(groups)); rng = np.random.RandomState(seed); rng.shuffle(ug)
    fold = {g: i % 5 for i, g in enumerate(ug)}; f = np.array([fold[g] for g in groups])
    gate = np.zeros(len(T))
    for k in range(5):
        tr = (f != k) & lab
        gate[f == k] = lgb.train(preg, lgb.Dataset(X1[tr], y[tr]), 200).predict(X1[f == k])
    for name, m in sets.items():
        p = np.zeros(len(T))
        for k in range(5):
            tr = (f != k) & lab
            Xa = np.vstack([X[tr], EX[m]]); ya = np.concatenate([y[tr], ey[m]])
            p[f == k] = lgb.train(prm, lgb.Dataset(Xa, (ya > 0).astype(float), weight=np.abs(ya) + 1e-3), 200).predict(X[f == k])
        for mode in ("all", "gate"):
            for dev in (False, True):
                tp = defaultdict(float)
                for i, t in enumerate(T):
                    if t["dev"] != dev or not lab[i]:
                        continue
                    use = p[i] > 0.5 and (mode == "all" or gate[i] > 0)
                    tp[t["dataset"]] += base[i] + (y[i] if use else 0)
                res[(name, mode, dev)].append([2 * tp[ds] / den[ds, dev] for ds in DS])
print("extra tables:", {k: int(v.sum()) for k, v in sets.items()})
for (name, mode, dev), v in sorted(res.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
    m = np.mean(v, axis=0)
    print(f"{'dev  ' if dev else 'bench'} {mode:4s} extra={name:12s}", " ".join(f"{ds} {x:.3f}" for ds, x in zip(DS, m)),
          "  BRGM per split", " ".join(f"{r[0]:.3f}" for r in v))

if len(sys.argv) > 3 and sys.argv[3] == "save":
    m = sets["agree>=0.95"]
    Xa = np.vstack([X[lab], EX[m]]); ya = np.concatenate([y[lab], ey[m]])
    lgb.train(prm, lgb.Dataset(Xa, (ya > 0).astype(float), weight=np.abs(ya) + 1e-3), 200).save_model(
        str(ROOT / "tablefind" / "tatr_choose_lgbm.txt"))
    print("saved chooser:", lab.sum(), "benchmark/dev tables +", m.sum(), "extra BRGM tables")
