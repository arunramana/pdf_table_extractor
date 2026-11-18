"""Train the small table net (needs PyTorch; users only need onnxruntime).

    python train/train_nn.py cache  data/fintabnet_train/manifest.jsonl data/dev_manifest.jsonl --out train_cache
    python train/train_nn.py fit    train_cache --epochs 30 --onnx tablefind/table_net.onnx

`cache` reads every page with our pdfium reader and stores its layout map and
target mask. `fit` trains a small U-Net, keeps the epoch with the best
validation F1 (validation = 10% of groups, never trained on) and exports ONNX.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ------------------------------------------------------------------ cache
def _cache_one(args):
    pdf, page, tables = args
    import pypdfium2 as pdfium
    from tablefind.loader import load_pdfium
    from tablefind.nn import rasterize, target_mask
    try:
        d = pdfium.PdfDocument(pdf)
        pd = load_pdfium(d, page - 1)
        d.close()
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    x = rasterize(pd)[:5]
    y = target_mask(pd, tables)
    return (np.packbits(x.astype(bool), axis=-1), np.packbits(y.astype(bool), axis=-1)), None


def cache(args):
    rows = []
    for m in args.manifests:
        base = Path(m).resolve().parent
        with open(m, encoding="utf-8") as fh:
            lines = fh.readlines()
        for line in lines:
            if line.strip():
                r = json.loads(line)
                p = base / r["pdf"]
                if not p.exists():  # paths may be relative to data/ instead
                    p = base.parent / r["pdf"]
                r["_pdf"] = str(p)
                rows.append(r)
    X, Y, G = [], [], []
    with ProcessPoolExecutor(args.workers) as ex:
        res = ex.map(_cache_one, [(r["_pdf"], r["page"], r["tables"]) for r in rows], chunksize=8)
        for r, (out, err) in zip(rows, res):
            if out is None:
                print("skip", r["pdf"], err)
                continue
            X.append(out[0])
            Y.append(out[1])
            G.append(r.get("group", r["pdf"]))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(args.out) / "cache.npz", X=np.stack(X), Y=np.stack(Y), G=np.array(G))
    print(f"cached {len(X)} pages")


# ------------------------------------------------------------------ model
def build_model(width: int = 8):
    import torch
    import torch.nn as nn

    def block(i, o, dil=1):
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=dil, dilation=dil, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=dil, dilation=dil, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self, cin=7, c=8):
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = block(cin, c), block(c, 2 * c), block(2 * c, 4 * c), block(4 * c, 4 * c)
            # bottleneck sees the whole page: dilated convs at 1/16 scale
            self.mid = nn.Sequential(block(4 * c, 4 * c, 2), block(4 * c, 4 * c, 4))
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.d4, self.d3 = block(8 * c, 4 * c), block(8 * c, 2 * c)
            self.d2, self.d1 = block(4 * c, c), block(2 * c, c)
            self.head = nn.Conv2d(c, 1, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            e4 = self.e4(self.pool(e3))
            m = self.mid(self.pool(e4))
            d4 = self.d4(torch.cat([self.up(m), e4], 1))
            d3 = self.d3(torch.cat([self.up(d4), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            return self.head(d1)

    return UNet(c=width)


def _unpack(Xp, Yp, idx, flip=False):
    from tablefind.nn import H, W
    x = np.unpackbits(Xp[idx], axis=-1)[..., :W].astype(np.float32)
    y = np.unpackbits(Yp[idx], axis=-1)[..., :W].astype(np.float32)
    if flip:
        x, y = x[..., ::-1], y[..., ::-1]
    n = len(idx)
    cx = np.broadcast_to(np.linspace(0, 1, W, dtype=np.float32)[None, None, None, :], (n, 1, H, W))
    cy = np.broadcast_to(np.linspace(0, 1, H, dtype=np.float32)[None, None, :, None], (n, 1, H, W))
    return np.concatenate([x, cx, cy], 1).copy(), y[:, None].copy()


def fit(args):
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    d = np.load(Path(args.cache) / "cache.npz")
    Xp, Yp, G = d["X"], d["Y"], d["G"]
    groups = sorted(set(G.tolist()))
    random.Random(0).shuffle(groups)
    val_groups = set(groups[: max(1, len(groups) // 10)])
    va = np.array([g in val_groups for g in G])
    tr_idx, va_idx = np.flatnonzero(~va), np.flatnonzero(va)
    print(f"train {len(tr_idx)} pages, val {len(va_idx)} pages ({len(val_groups)} groups)")

    model = build_model(args.width)
    print("params", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.epochs * (len(tr_idx) // args.bs + 1))
    bce = torch.nn.BCEWithLogitsLoss()

    def loss_fn(logit, y):
        p = torch.sigmoid(logit)
        inter = (p * y).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        return bce(logit, y) + dice.mean()

    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = np.random.default_rng(ep).permutation(tr_idx)
        tot = 0.0
        for k in range(0, len(perm), args.bs):
            idx = np.sort(perm[k:k + args.bs])
            x, y = _unpack(Xp, Yp, idx, flip=bool(np.random.rand() < 0.5))
            logit = model(torch.from_numpy(x))
            loss = loss_fn(logit, torch.from_numpy(y))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        tp = fp = fn = 0.0
        with torch.no_grad():
            for k in range(0, len(va_idx), 64):
                idx = va_idx[k:k + 64]
                x, y = _unpack(Xp, Yp, idx)
                p = torch.sigmoid(model(torch.from_numpy(x))).numpy() >= 0.5
                tp += (p & (y > 0)).sum()
                fp += (p & (y == 0)).sum()
                fn += (~p & (y > 0)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        print(f"epoch {ep + 1}: loss {tot / len(tr_idx):.4f}  val pixel-F1 {f1:.4f}  {time.time() - t0:.0f}s", flush=True)
        if f1 > best:
            best = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    from tablefind.nn import CHANNELS, H, W
    dummy = torch.zeros(1, CHANNELS, H, W)
    torch.onnx.export(model, dummy, args.onnx, input_names=["layout"], output_names=["logit"],
                      dynamic_axes={"layout": {0: "n"}, "logit": {0: "n"}}, opset_version=17,
                      dynamo=False)
    print(f"best val pixel-F1 {best:.4f}; exported {args.onnx}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("manifests", nargs="+")
    c.add_argument("--out", default="train_cache")
    c.add_argument("--workers", type=int, default=4)
    f = sub.add_parser("fit")
    f.add_argument("cache")
    f.add_argument("--epochs", type=int, default=30)
    f.add_argument("--bs", type=int, default=16)
    f.add_argument("--threads", type=int, default=4)
    f.add_argument("--width", type=int, default=8, help="channels in the first layer")
    f.add_argument("--onnx", default=str(ROOT / "tablefind" / "table_net.onnx"))
    a = ap.parse_args()
    cache(a) if a.cmd == "cache" else fit(a)


if __name__ == "__main__":
    main()
