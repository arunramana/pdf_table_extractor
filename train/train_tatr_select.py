"""Train the Table Transformer gate and chooser (tablefind/tatr_select.py) from train/tatr_eval_tables.py output,
chooser (adds how much the two readings agree). Out-of-fold by document group.
usage: ana_select.py EV.pkl"""
import sys, pickle, re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [r"C:/coding/pdf_table_extractor/bench", r"C:/coding/pdf_table_extractor"]
import numpy as np

sys.path.insert(0, r"C:/coding/pdf_table_extractor")
from tablefind.tatr_select import cheap_features, pair_features  # noqa: E402


def agree(j):
    from run_structure import _pair_scores
    a, b = j
    if not a or not b:
        return (0.0, 0.0, 0.0)
    return _pair_scores((a, b))


def main(p):
    import lightgbm as lgb
    d = pickle.load(open(p, "rb"))
    T, P = d["tables"], d["pages"]
    X1 = np.array([cheap_features(t["probs"], t.get("nlines", 0), t["ours"]) for t in T])
    X2 = np.array([pair_features(x, t["tatr"], t["ours"]) for x, t in zip(X1, T)])
    lab = np.array([t.get("s_ours") is not None for t in T])
    y = np.array([(t["s_tatr"][1] if t.get("s_tatr") else (0 if t.get("tatr") else t["s_ours"][1])) - t["s_ours"][1]
                  if t.get("s_ours") else 0.0 for t in T])
    def fam(g):  # one report in several files (RP-61170-FR, RP-61170-FR_Kwale, ...) is one fold group
        m = re.match(r"brgm:(?:Rapport_)?(RP[-_]\d+)", g)
        return "brgm:" + m.group(1).replace("_", "-") if m else g
    groups = np.array([fam(t["group"]) for t in T])
    ug = sorted(set(groups)); rng = np.random.RandomState(0); rng.shuffle(ug)
    fold = {g: i % 5 for i, g in enumerate(ug)}
    f = np.array([fold[g] for g in groups])
    prm = dict(objective="regression", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
               feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=4)
    oof1, oof2 = np.zeros(len(T)), np.zeros(len(T))
    for k in range(5):
        tr = (f != k) & lab
        m1 = lgb.train(prm, lgb.Dataset(X1[tr], y[tr]), 200)
        m2 = lgb.train(prm, lgb.Dataset(X2[tr], y[tr]), 200)
        oof1[f == k] = m1.predict(X1[f == k]); oof2[f == k] = m2.predict(X2[f == k])
    for t, a, b in zip(T, oof1, oof2):
        t["g1"], t["g2"] = a, b

    def f1(ds, dev, use):
        tabs = [t for t in T if t["dataset"] == ds and t["dev"] == dev]
        pages = [q for q in P if q["dataset"] == ds and q["dev"] == dev]
        tp = sum((t["s_tatr"][1] if (use(t) and t.get("s_tatr")) else t["s_ours"][1]) for t in tabs if t.get("s_ours"))
        return 2 * tp / max(1, sum(q["ngt"] + q["npred"] for q in pages))
    DS = ("brgm", "icdar", "fintabnet")
    for dev in (False, True):
        print("DEV" if dev else "BENCHMARK")
        print("  ours          ", " ".join(f"{ds} {f1(ds, dev, lambda t: False):.3f}" for ds in DS))
        print("  tatr all      ", " ".join(f"{ds} {f1(ds, dev, lambda t: True):.3f}" for ds in DS))
        for gth in (-1, 0.0, 0.01, 0.02, 0.05):
            for cth in (0.0, 0.01, 0.02):
                use = lambda t, a=gth, c=cth: t["g1"] > a and t["g2"] > c
                share = np.mean([t["g1"] > gth for t in T if t["dev"] == dev])
                print(f"  gate>{gth:<5} run {share:4.0%} choose>{cth:<4}", " ".join(f"{ds} {f1(ds, dev, use):.3f}" for ds in DS))
    pickle.dump(dict(X1=X1, X2=X2, y=y, lab=lab, groups=groups), open(Path(p).with_suffix(".feat.pkl"), "wb"))


if __name__ == "__main__":
    main(sys.argv[1])


def save(p, out_dir=r"C:/coding/pdf_table_extractor/tablefind"):
    """Final gate and chooser, trained on every labelled table (benchmark and dev pages)."""
    import lightgbm as lgb
    F = pickle.load(open(Path(p).with_suffix(".feat.pkl"), "rb"))
    prm = dict(objective="regression", learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
               feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0, num_threads=4,
               deterministic=True)
    lab = F["lab"]
    lgb.train(prm, lgb.Dataset(F["X1"][lab], F["y"][lab]), 200).save_model(str(Path(out_dir) / "tatr_gate_lgbm.txt"))
    lgb.train(prm, lgb.Dataset(F["X2"][lab], F["y"][lab]), 200).save_model(str(Path(out_dir) / "tatr_choose_lgbm.txt"))
    print("saved gate and chooser to", out_dir)
