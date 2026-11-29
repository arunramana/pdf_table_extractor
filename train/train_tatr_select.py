"""3-way out-of-fold chooser on eval_mix output: ours (with stacked split), TATR grid, or TATR
boundaries on our cells (mix 1.01/1.01 + split). Gate decides whether TATR runs at all.
usage: ana_mix_choose.py MIX.pkl [save]"""
import sys, pickle
from collections import defaultdict
sys.path[:0] = [r"C:/coding/pdf_table_extractor/out/tatr", r"C:/coding/pdf_table_extractor"]
import os
import numpy as np
import lightgbm as lgb
from ana_select import fam
from tablefind.tatr_select import cheap_features, pair_features

d = pickle.load(open(sys.argv[1], "rb"))
T, P = d["tables"], d["pages"]
DS = ("brgm", "icdar", "fintabnet")
MIX = ("mix", 1.01, 1.01, 1)
den = defaultdict(float)
for q in P:
    den[q["dataset"], q["dev"]] += q["ngt"] + q["npred"]
for t in T:   # tables we did not re-read (sideways views): main's reading, no alternatives
    if not t.get("ours1") and t.get("s", {}).get("run_html"):
        t["ours1"] = t["run_html"]; t["s"]["ours1"] = t["s"]["run_html"]
T = [t for t in T if t.get("ours1")]


def c(t, k):
    s = t.get("s", {})
    x = s.get(k)
    return x[1] if x else None


lab = np.array([c(t, "ours1") is not None for t in T])
base = np.array([c(t, "ours1") or 0 for t in T])
yt = np.array([(c(t, "tatr") if c(t, "tatr") is not None else b) - b for t, b in zip(T, base)])
ym = np.array([(c(t, MIX) if c(t, MIX) is not None else b) - b for t, b in zip(T, base)])
X1 = np.array([cheap_features(t.get("probs"), t.get("nlines", 0), t["ours1"]) for t in T])
X2 = np.array([pair_features(x, t.get("tatr"), t["ours1"]) for x, t in zip(X1, T)])
groups = np.array([fam(t["group"]) for t in T])
ug = sorted(set(groups)); rng = np.random.RandomState(int(os.environ.get("SEED", "0"))); rng.shuffle(ug)
fold = {g: i % 5 for i, g in enumerate(ug)}
f = np.array([fold[g] for g in groups])
prm = dict(objective="regression", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
           feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=4,
           deterministic=True)
g_oof, t_oof, m_oof = np.zeros(len(T)), np.zeros(len(T)), np.zeros(len(T))
import os
ybest = yt if os.environ.get("TATR_ONLY") else np.maximum(yt, ym)
for k in range(5):
    tr = (f != k) & lab
    g_oof[f == k] = lgb.train(prm, lgb.Dataset(X1[tr], ybest[tr]), 200).predict(X1[f == k])
    if os.environ.get("OBJ") == "bin":   # classify "TATR is better", weighted by how much
        pb = dict(prm, objective="binary")
        t_oof[f == k] = lgb.train(pb, lgb.Dataset(X2[tr], (yt[tr] > 0).astype(float), weight=np.abs(yt[tr]) + 1e-3),
                                  200).predict(X2[f == k]) - 0.5
    else:
        t_oof[f == k] = lgb.train(prm, lgb.Dataset(X2[tr], yt[tr]), 200).predict(X2[f == k])
    m_oof[f == k] = lgb.train(prm, lgb.Dataset(X2[tr], ym[tr]), 200).predict(X2[f == k])


def score(dev, gth, cth, opts=("tatr", "mix")):
    tp = defaultdict(float)
    run = 0
    for i, t in enumerate(T):
        if t["dev"] != dev or not lab[i]:
            continue
        s = base[i]
        if g_oof[i] > gth:
            run += 1
            cand = []
            if "tatr" in opts: cand.append((t_oof[i], c(t, "tatr")))
            if "mix" in opts: cand.append((m_oof[i], c(t, MIX)))
            p, v = max(cand, key=lambda x: x[0])
            if p > cth and v is not None:
                s = v
        tp[t["dataset"]] += s
    n = sum(1 for i, t in enumerate(T) if t["dev"] == dev and lab[i])
    return {ds: 2 * tp[ds] / den[ds, dev] for ds in DS}, run / max(1, n)


for dev in (False, True):
    print("DEV" if dev else "BENCHMARK")
    for opts in (("tatr",), ("mix",), ("tatr", "mix")):
        for gth in (-1.0, 0.0, 0.01, 0.02):
            r, share = score(dev, gth, 0.0, opts)
            print(f"  {'+'.join(opts):9s} gate>{gth:<5} runs {share:4.0%}", " ".join(f"{ds} {r[ds]:.3f}" for ds in DS))
    # upper bound
    tp = defaultdict(float)
    for i, t in enumerate(T):
        if t["dev"] == dev and lab[i]:
            tp[t["dataset"]] += max(base[i], base[i] + yt[i], base[i] + ym[i])
    print("  best of 3 ", " ".join(f"{ds} {2 * tp[ds] / den[ds, dev]:.3f}" for ds in DS))

if len(sys.argv) > 2 and sys.argv[2] == "save":
    out = r"C:/coding/pdf_table_extractor/tablefind"
    lgb.train(prm, lgb.Dataset(X1[lab], ybest[lab]), 200).save_model(out + "/tatr_gate_lgbm.txt")
    pb = dict(prm, objective="binary")
    lgb.train(pb, lgb.Dataset(X2[lab], (yt[lab] > 0).astype(float), weight=np.abs(yt[lab]) + 1e-3),
              200).save_model(out + "/tatr_choose_lgbm.txt")
    lgb.train(prm, lgb.Dataset(X2[lab], ym[lab]), 200).save_model(out + "/tatr_mix_lgbm.txt")
    print("saved gate, chooser (TATR grid) and chooser (mixed grid)")

if len(sys.argv) > 2 and sys.argv[2] == "save":
    import json, os
    FD = r"C:/coding/pdf_table_extractor/out/tatr/" + os.environ.get("FOLDS_OUT", "folds3")
    os.makedirs(FD, exist_ok=True)
    for k in range(5):
        tr = (f != k) & lab
        lgb.train(prm, lgb.Dataset(X1[tr], ybest[tr]), 200).save_model(f"{FD}/gate_{k}.txt")
        lgb.train(dict(prm, objective="binary"), lgb.Dataset(X2[tr], (yt[tr] > 0).astype(float), weight=np.abs(yt[tr]) + 1e-3),
                  200).save_model(f"{FD}/choose_{k}.txt")
    json.dump(fold, open(f"{FD}/folds.json", "w"))
    print("saved fold models", FD)
