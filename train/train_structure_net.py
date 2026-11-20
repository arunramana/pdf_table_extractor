"""Train the rows-and-columns net (tablefind/structure_net.py). Needs PyTorch;
users only need onnxruntime.

    python train/prep_pubtables.py ...            # PubTables-1M -> shards
    python train/train_structure_net.py SHARD_DIR --epochs 1 --ckpt full.pt
    # fine-tune on PubTables + FinTabNet (train/prep_fintabnet.py), as shipped:
    python train/train_structure_net.py SHARD_DIR --init full.pt --fin FIN_DIR/fintabnet_train_000.pkl \
        --fin-repeat 6 --limit 60000 --epochs 1 --lr 5e-4 --keep-last --onnx tablefind/structure_net.onnx

The net draws each table's words on a small canvas (structure_net.rasterize)
and predicts, per canvas row, "between two table rows" and, per canvas
column, "between two table columns". Training runs at half resolution with
a BCE loss; validation reports F1 of the row breaks and column gaps it
recovers on held-out PubTables-1M val tables.
"""

from __future__ import annotations

import argparse
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tablefind.structure_net import canvas_scale, rasterize, runs  # noqa: E402


# --------------------------------------------------------------------- model
def pool(f, axis):
    return torch.cat([f.mean(dim=axis), f.amax(dim=axis)], 1)


def conv1d_stack(cin, ch):
    return nn.Sequential(
        nn.Conv1d(cin, ch, 5, padding=2), nn.ReLU(),
        nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.ReLU(),
        nn.Conv1d(ch, ch, 5, padding=8, dilation=4), nn.ReLU())


class StructNet(nn.Module):
    """2-D convs see the table at 1/2 and 1/4 scale; each axis is then
    squeezed to a 1-D profile (mean and max across the other axis) and 1-D
    convs read the rhythm of rows or columns. Output at 1/2 scale, repeated
    to canvas resolution."""

    def __init__(self, ch=32):
        super().__init__()
        c = ch

        def blk(i, o, d=1, s=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=d, dilation=d), nn.BatchNorm2d(o), nn.ReLU())
        self.enc_half = blk(4, 16, s=2)                                    # 1/2
        self.enc_quarter = nn.Sequential(blk(16, c, s=2), blk(c, c, 2), blk(c, c, 4), blk(c, c, 8))  # 1/4
        self.rows_q, self.cols_q = conv1d_stack(2 * c, 48), conv1d_stack(2 * c, 48)
        fine = 2 * (16 + 4) + 48
        self.rows_out = nn.Sequential(nn.Conv1d(fine, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 1, 3, padding=1))
        self.cols_out = nn.Sequential(nn.Conv1d(fine, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 1, 3, padding=1))

    def forward(self, x):
        h = self.enc_half(x)
        q = self.enc_quarter(h)
        hx = torch.cat([h, F.avg_pool2d(x, 2)], 1)
        out = []
        for axis, coarse, head in ((3, self.rows_q, self.rows_out), (2, self.cols_q, self.cols_out)):
            z = coarse(pool(q, axis)).repeat_interleave(2, dim=2)   # 1/4 -> 1/2
            f = pool(hx, axis)
            z = head(torch.cat([f, z[:, :, :f.shape[2]]], 1))[:, 0]
            out.append(z.repeat_interleave(2, dim=1))                # 1/2 -> canvas
        return out[0], out[1]


# ---------------------------------------------------------------------- data
def justify(boxes, cols, rng, p=0.25):
    """Augmentation: spread the words of some cell lines across their
    column, as justified text in reports does (wide gaps inside a cell)."""
    if len(cols) == 0 or len(boxes) < 3:
        return boxes
    edges = np.concatenate([[-1e9], (cols[:, 0] + cols[:, 1]) / 2, [1e9]])
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    col = np.searchsorted(edges, cx) - 1
    line = np.round((boxes[:, 1] + boxes[:, 3]) / 2 / max(1e-3, np.median(boxes[:, 3] - boxes[:, 1])) * 2)
    right = {c: boxes[col == c, 2].max() for c in np.unique(col)}
    out = boxes.copy()
    keys = {}
    for i, k in enumerate(zip(line, col)):
        keys.setdefault(k, []).append(i)
    for (ln, c), idx in keys.items():
        if len(idx) < 2 or rng.uniform(0, 1) > p:
            continue
        idx = sorted(idx, key=lambda i: boxes[i, 0])
        room = right[c] - boxes[idx[-1], 2]
        if room <= 0:
            continue
        step = room * rng.uniform(0.3, 1.0) / (len(idx) - 1)
        for j, i in enumerate(idx):
            out[i, [0, 2]] += j * step
    return out


def sample(t, rng=None):
    """Canvas, row target, column target for one table record."""
    lh = t["lh"]
    boxes = t["boxes"].astype(np.float64)
    w, h = t["w"], t["h"]
    dx = dy = 0.0
    if rng is not None:
        # scale jitter, sub-pixel shift, taller/shorter word boxes (PDF
        # readers disagree on box height), justified cell text
        boxes = justify(boxes, t["cols"], rng)
        g = rng.uniform(0.85, 1.2)
        cy, hh = (boxes[:, 1] + boxes[:, 3]) / 2, (boxes[:, 3] - boxes[:, 1]) / 2 * g
        boxes[:, 1], boxes[:, 3] = cy - hh, cy + hh
        lh = lh * g * rng.uniform(0.85, 1.2)
        dx, dy = rng.uniform(0, 2), rng.uniform(0, 2)
        boxes = boxes + [dx, dy, dx, dy]
        w, h = w + 2, h + 2
    x, s = rasterize(boxes, t["num"], w, h, lh)
    H, W = x.shape[1:]
    ry = np.zeros(H, np.float32)
    cx = np.zeros(W, np.float32)
    for tgt, bands, off, n in ((ry, t["rows"], dy, H), (cx, t["cols"], dx, W)):
        for a, z in bands:
            a, z = (a + off) * s, (z + off) * s
            if z - a < 2:  # at least 2 canvas pixels, so the half-scale output can hit it
                m = (a + z) / 2
                a, z = m - 1, m + 1
            tgt[int(np.clip(np.floor(a), 0, n - 1)):int(np.clip(np.ceil(z), 1, n))] = 1
    return x, ry, cx


def batches(tables, bs, rng, train=True):
    order = list(range(len(tables)))
    if train:
        rng.shuffle(order)
    # bucket by canvas size so padding stays small
    chunks = [order[i:i + bs * 50] for i in range(0, len(order), bs * 50)]
    for ch in chunks:
        def size(i):
            t = tables[i]
            _, W, H = canvas_scale(t["w"], t["h"], t["lh"])
            return H * W
        ch.sort(key=size)
        bl = [ch[i:i + bs] for i in range(0, len(ch), bs)]
        if train:
            rng.shuffle(bl)
        for b in bl:
            items = [sample(tables[i], rng if train else None) for i in b]
            H = max(it[0].shape[1] for it in items)
            W = max(it[0].shape[2] for it in items)
            X = np.zeros((len(items), 4, H, W), np.float32)
            RY = np.zeros((len(items), H), np.float32)
            CX = np.zeros((len(items), W), np.float32)
            MY = np.zeros((len(items), H), np.float32)
            MX = np.zeros((len(items), W), np.float32)
            for k, (x, ry, cx) in enumerate(items):
                X[k, :, :x.shape[1], :x.shape[2]] = x
                RY[k, :len(ry)] = ry
                CX[k, :len(cx)] = cx
                MY[k, :len(ry)] = 1
                MX[k, :len(cx)] = 1
            yield b, torch.from_numpy(X), torch.from_numpy(RY), torch.from_numpy(CX), \
                torch.from_numpy(MY), torch.from_numpy(MX)


def load(dirpath, split, limit=None):
    out = []
    for p in sorted(Path(dirpath).glob(f"{split}_*.pkl")):
        with open(p, "rb") as f:
            out += pickle.load(f)
        if limit and len(out) >= limit:
            break
    # drop the extremes: tables too big to read on a 640 px canvas, or no words
    out = [t for t in out if len(t["boxes"]) >= 2 and t["lh"] > 0
           and max(t["w"], t["h"]) / t["lh"] * 6 <= 2.5 * 512]
    return out[:limit] if limit else out


def bce(logit, y, m):
    pos = (y * m).sum().clamp(min=1)
    neg = ((1 - y) * m).sum().clamp(min=1)
    pw = (neg / pos).clamp(max=10.0)
    loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw, reduction="none")
    return (loss * m).sum() / m.sum()


# ---------------------------------------------------------------- validation
def band_f1(pred_runs, gold, tol=0):
    """Matched separators: a predicted run matches a gold band it overlaps."""
    used, tp = set(), 0
    for a, z in pred_runs:
        for j, (ga, gz) in enumerate(gold):
            if j not in used and min(z, gz + tol) - max(a, ga - tol) > 0:
                used.add(j)
                tp += 1
                break
    return tp, len(pred_runs), len(gold)


@torch.no_grad()
def validate(model, tables, bs=32):
    model.eval()
    acc = {"rows": [0, 0, 0], "cols": [0, 0, 0]}
    exact = 0
    for b, X, RY, CX, MY, MX in batches(tables, bs, None, train=False):
        r, c = model(X)
        r, c = torch.sigmoid(r).numpy(), torch.sigmoid(c).numpy()
        for k, i in enumerate(b):
            t = tables[i]
            _, s = None, canvas_scale(t["w"], t["h"], t["lh"])[0]
            H, W = int(MY[k].sum()), int(MX[k].sum())
            ok = True
            for key, p, gold in (("rows", r[k, :H], t["rows"]), ("cols", c[k, :W], t["cols"])):
                pr = runs(p, 0.5)
                g = [(a * s, z * s) for a, z in gold]
                tp, np_, ng = band_f1(pr, g, tol=1)
                for q, v in enumerate((tp, np_, ng)):
                    acc[key][q] += v
                ok &= tp == np_ == ng
            exact += ok
    model.train()
    out = {}
    for key, (tp, np_, ng) in acc.items():
        p, rr = tp / max(1, np_), tp / max(1, ng)
        out[key] = 2 * p * rr / max(1e-9, p + rr)
    out["exact"] = exact / max(1, len(tables))
    return out


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--ckpt", default="structure_net.pt")
    ap.add_argument("--onnx", default=str(ROOT / "tablefind" / "structure_net.onnx"))
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--init", help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--fin", help="FinTabNet shard from train/prep_fintabnet.py to mix in")
    ap.add_argument("--fin-repeat", type=int, default=1)
    ap.add_argument("--keep-last", action="store_true",
                    help="export the last checkpoint, not the best on PubTables val")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = random.Random(0)
    nrng = np.random.default_rng(0)
    train = load(a.shards, "train", a.limit)
    if a.fin:  # fine-tuning mix: FinTabNet training tables, repeated
        with open(a.fin, "rb") as f:
            fin = [t for t in pickle.load(f) if len(t["boxes"]) >= 2 and t["lh"] > 0]
        print(f"FinTabNet {len(fin)} tables x {a.fin_repeat}", flush=True)
        train = train + fin * a.fin_repeat
    val = load(a.shards, "val", a.val)
    print(f"train {len(train)} tables, val {len(val)}", flush=True)
    model = StructNet(a.ch)
    if a.init:  # start from a trained net (fine-tuning)
        model.load_state_dict(torch.load(a.init))
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = int(a.epochs * len(train) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps + 10, pct_start=0.05)
    best, step, t0 = -1, 0, time.time()
    state = Path(a.ckpt).with_suffix(".state")
    if state.exists():  # resume after an interruption
        st = torch.load(state, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        best, step = st["best"], st["step"]
        rng.seed(step)
        nrng = np.random.default_rng(step)
        print(f"resumed at step {step}", flush=True)

    class R:  # numpy rng with the random.Random shuffle API used by batches()
        def shuffle(self, x):
            rng.shuffle(x)

        def uniform(self, lo, hi):
            return nrng.uniform(lo, hi)

    run_loss = 0.0
    while step < steps:
        for _, X, RY, CX, MY, MX in batches(train, a.bs, R()):
            r, c = model(X)
            loss = bce(r, RY, MY) + bce(c, CX, MX)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run_loss = 0.98 * run_loss + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 200 == 0:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                best=best, step=step), str(state) + ".tmp")
                Path(str(state) + ".tmp").replace(state)
                print(f"step {step}/{steps} loss {run_loss:.4f} {time.time() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step >= steps:
                v = validate(model, val)
                score = v["rows"] + v["cols"]
                print(f"  val rows-F1 {v['rows']:.4f} cols-F1 {v['cols']:.4f} exact {v['exact']:.3f}", flush=True)
                if score > best or a.keep_last:
                    best = score
                    torch.save(model.state_dict(), a.ckpt)
            if step >= steps:
                break
    model.load_state_dict(torch.load(a.ckpt))
    export(model, a.onnx)


def export(model, path):
    model.eval()
    dummy = torch.zeros(1, 4, 64, 128)
    torch.onnx.export(model, dummy, path, input_names=["layout"], output_names=["rows", "cols"],
                      dynamic_axes={"layout": {0: "b", 2: "h", 3: "w"}, "rows": {0: "b", 1: "h"},
                                    "cols": {0: "b", 1: "w"}}, opset_version=17, dynamo=False)
    print("exported", path, flush=True)


if __name__ == "__main__":
    main()
