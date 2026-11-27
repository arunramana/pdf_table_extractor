"""Train the LightGBM rescorer that ships with tablefind (method="hybrid").

    python bench/run_structure.py extract data/manifest_struct.jsonl --out results/struct --methods align_nn
    python train/train_rescorer.py results/struct/raw.pkl --exclude-groups data/dev_groups.json

Uses the same features, labels (candidate overlaps a true table at IoU >= 0.5)
and LightGBM settings as the benchmark's out-of-fold rescorer, but trains one
model on every page given. The benchmark never uses this file: it trains its
own models fold by fold, so its scores stay honest.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="+", help="raw.pkl from run_structure.py or run_bench.py with method "
                    "align_nn; several are pooled (e.g. one scan-mode run per simulated scanner)")
    ap.add_argument("--exclude-groups", default=None, help="JSON list of groups to leave out")
    ap.add_argument("--out", default=None, help="default: tablefind/rescorer_lgbm.txt "
                    "(rescorer_scan_lgbm.txt for runs with the pixel detector's features)")
    a = ap.parse_args()

    import lightgbm as lgb
    import numpy as np
    from run_bench import LGBM_PARAMS, LGBM_ROUNDS
    from tablefind.geometry import iou
    from tablefind.pipeline import FEATURES, SCAN_FEATURES

    results = []
    for f in a.raw:
        with open(f, "rb") as fh:
            results += pickle.load(fh)["results"]
    if a.exclude_groups:
        with open(a.exclude_groups, encoding="utf-8") as fh:
            dev = set(json.load(fh))
        results = [r for r in results if r.get("group") not in dev]
    X, y = [], []
    for r in results:
        for box, _, feats in r.get("align_nn_cands", []):
            X.append(feats)
            y.append(1 if max((iou(box, g) for g in r["gt"]), default=0.0) >= 0.5 else 0)
    if not X:
        sys.exit("no align_nn candidates in that file")
    X, y = np.array(X), np.array(y)
    names = FEATURES if X.shape[1] == len(FEATURES) else SCAN_FEATURES
    assert X.shape[1] == len(names), (X.shape, len(names))
    out = a.out or str(ROOT / "tablefind" / ("rescorer_lgbm.txt" if names is FEATURES else "rescorer_scan_lgbm.txt"))
    model = lgb.train(LGBM_PARAMS, lgb.Dataset(X, y, feature_name=names),
                      num_boost_round=LGBM_ROUNDS)
    model.save_model(out)
    print(f"trained on {len(results)} pages, {len(y)} candidates ({y.mean():.1%} tables) -> {out}")


if __name__ == "__main__":
    main()
