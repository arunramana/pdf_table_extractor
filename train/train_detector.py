"""Train the table detector that reads page pixels (needs PyTorch; users only
need onnxruntime). It finds table boxes on scanned pages before any OCR runs.

    python train/train_detector.py render data/fintabnet_train/manifest.jsonl data/dev_manifest.jsonl --out out/det/pages
    python train/train_detector.py fit out/det/pages --epochs 60 --onnx tablefind/table_pixels.onnx

`render` draws every answer-key page once at RENDER_DPI (gray PNG) in the
page's own frame (the frame the boxes use). `fit` trains a small U-Net on
those pages, each one put through a random simulated scan as it is drawn
(gray paper, blur, tilt, noise, dust, JPEG, sometimes 1-bit, sometimes turned
a quarter turn), and exports ONNX. Validation = 10% of groups, never trained
on; it scores box F1 (IoU >= 0.5) on clean and on scanned copies.

The net's two outputs (tablefind/detect.py): the inside of every table, and
its core (the box with a fifth cut from each side), which keeps tables that
nearly touch apart.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RENDER_DPI = 144


# ------------------------------------------------------------------ render
def _render_one(job):
    pdf, page, out = job
    import pypdfium2 as pdfium
    from PIL import Image
    from tablefind.ocr import _page_info, render
    try:
        doc = pdfium.PdfDocument(pdf)
        W, H, _ = _page_info(doc, page - 1)
        r = render(doc, page - 1, None, RENDER_DPI)
        doc.close()
    except Exception as e:  # noqa: BLE001
        return None, str(e)
    Image.fromarray(r.img).save(out, compress_level=6)
    return (W, H), None


def render(args):
    rows = []
    for m in args.manifests:
        base = Path(m).resolve().parent
        for line in open(m, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            p = base / r["pdf"]
            if not p.exists():   # paths may be relative to data/ instead
                p = base.parent / r["pdf"]
            r["_pdf"] = str(p)
            rows.append(r)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(r["_pdf"], r["page"], str(out / f"{i:05d}.png")) for i, r in enumerate(rows)]
    index = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (r, (res, err)) in enumerate(zip(rows, ex.map(_render_one, jobs, chunksize=8))):
            if res is None:
                print("skip", r["pdf"], err)
                continue
            index.append({"png": Path(jobs[i][2]).name, "w": res[0], "h": res[1],
                          "tables": r["tables"], "group": r.get("group", r["pdf"]),
                          "dataset": r["dataset"]})
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
    (out / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in index), encoding="utf-8")
    print(f"rendered {len(index)} pages")


# ------------------------------------------------------------- simulate a scan
def scan_params(rng: random.Random, clean_share: float = 0.3) -> dict:
    """Random scanner settings, from clean to worse than bench/degrade.py's
    "poor" preset."""
    if rng.random() < clean_share:
        return dict(paper=255, ink=0, blur=0.0, skew=0.0, noise=0, dust=0.0, jpeg=0, binar=False,
                    lowres=1.0)
    return dict(
        paper=rng.uniform(200, 255), ink=rng.uniform(0, 90),
        blur=rng.choice([0.0, rng.uniform(0.3, 1.8)]),
        skew=rng.uniform(-3.0, 3.0) if rng.random() < 0.7 else 0.0,
        noise=rng.uniform(0, 22), dust=rng.choice([0.0, rng.uniform(0, 0.004)]),
        jpeg=rng.choice([0, int(rng.uniform(25, 95))]),
        binar=rng.random() < 0.1,
        lowres=rng.choice([1.0, 1.0, rng.uniform(0.5, 1.0)]))   # scanned at lower dpi first


def rot_point(x, y, cx, cy, a_deg):
    """Where (x, y) lands when the image turns a_deg counter-clockwise about
    (cx, cy), as PIL's Image.rotate turns it (y runs down)."""
    a = math.radians(a_deg)
    dx, dy = x - cx, y - cy
    return cx + dx * math.cos(a) + dy * math.sin(a), cy - dx * math.sin(a) + dy * math.cos(a)


def simulate(img: np.ndarray, boxes_px, p: dict, rng: random.Random, out_hw):
    """img: gray uint8 at RENDER_DPI; boxes in its pixels. Returns the
    scanned image resized to out_hw and the boxes in its pixels."""
    from PIL import Image, ImageFilter
    H0, W0 = img.shape
    im = Image.fromarray(img)
    if p["lowres"] < 1.0:
        im = im.resize((max(8, int(W0 * p["lowres"])), max(8, int(H0 * p["lowres"]))), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = p["ink"] + a * (p["paper"] - p["ink"])
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if p["blur"]:
        im = im.filter(ImageFilter.GaussianBlur(p["blur"]))
    boxes = [tuple(b) for b in boxes_px]
    if p["skew"]:
        sw, sh = im.size
        im = im.rotate(p["skew"], resample=Image.BILINEAR, fillcolor=int(p["paper"]))
        cx, cy, f = W0 / 2, H0 / 2, 1.0
        nb = []
        for x0, t, x1, b in boxes:
            pts = [rot_point(x, y, cx, cy, p["skew"]) for x, y in ((x0, t), (x1, t), (x0, b), (x1, b))]
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            nb.append((min(xs), min(ys), max(xs), max(ys)))
        boxes = nb
    a = np.asarray(im, dtype=np.float32)
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    if p["noise"]:
        a = a + nrng.normal(0, p["noise"], a.shape)
    if p["dust"]:
        m = nrng.random(a.shape) < p["dust"]
        a[m] = nrng.uniform(0, 120, int(m.sum()))
    a = np.clip(a, 0, 255).astype(np.uint8)
    if p["binar"]:
        a = np.where(a < rng.uniform(120, 180), 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    if p["jpeg"]:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=p["jpeg"])
        im = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    oh, ow = out_hw
    im = im.resize((ow, oh), Image.BILINEAR)
    sx, sy = ow / W0, oh / H0
    return np.asarray(im, dtype=np.uint8), [(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in boxes]


def turn(img: np.ndarray, boxes, k: int):
    """np.rot90(img, k) and the boxes with it (pixels)."""
    from tablefind.orient import box_to_view
    H, W = img.shape
    return np.ascontiguousarray(np.rot90(img, k)), [box_to_view(b, k, W, H) for b in boxes]


def targets(boxes, hw, stride: int):
    """(inside, core) masks at 1/stride of an image of size hw."""
    from tablefind.detect import CORE
    h, w = (hw[0] + stride - 1) // stride, (hw[1] + stride - 1) // stride
    inside = np.zeros((h, w), np.float32)
    core = np.zeros((h, w), np.float32)
    for x0, t, x1, b in boxes:
        x0, t, x1, b = x0 / stride, t / stride, x1 / stride, b / stride
        inside[max(0, int(round(t))):max(0, int(round(b))), max(0, int(round(x0))):max(0, int(round(x1)))] = 1
        dx, dy = CORE * (x1 - x0), CORE * (b - t)
        c0, c1 = int(round(x0 + dx)), int(round(x1 - dx))
        r0, r1 = int(round(t + dy)), int(round(b - dy))
        if c1 <= c0:
            c0 = c1 = int((x0 + x1) / 2)
            c1 += 1
        if r1 <= r0:
            r0 = int((t + b) / 2)
            r1 = r0 + 1
        core[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = 1
    return inside, core


CROP_SHARE = 0.12   # pages made into a one-table "crop" page (a table pasted on its own page)


def crop_page(img: np.ndarray, boxes, s: float, rng: random.Random):
    """One table cut out with a small random margin and set on a white page
    with a margin of its own, as table crops are often shared (and as the
    real-scan test set is made)."""
    b = boxes[rng.randrange(len(boxes))]
    H, W = img.shape
    m = rng.uniform(0, 30) * s
    x0, t = int(max(0, b[0] - m)), int(max(0, b[1] - m))
    x1, bt = int(min(W, b[2] + m)), int(min(H, b[3] + m))
    cut = img[t:bt, x0:x1]
    M = int(rng.uniform(10, 72) * s)
    page = np.full((cut.shape[0] + 2 * M, cut.shape[1] + 2 * M), 255, np.uint8)
    page[M:M + cut.shape[0], M:M + cut.shape[1]] = cut
    keep = []
    for o in boxes:   # every table (part) left inside the cut
        a = (max(o[0], x0), max(o[1], t), min(o[2], x1), min(o[3], bt))
        if a[2] - a[0] > 0.8 * (o[2] - o[0]) and a[3] - a[1] > 0.8 * (o[3] - o[1]):
            keep.append((a[0] - x0 + M, a[1] - t + M, a[2] - x0 + M, a[3] - t + M))
    return page, keep


class PageSet:
    """torch Dataset of rendered pages with random simulated scans."""

    def __init__(self, root: Path, rows, train: bool, seed: int = 0, preset=None):
        self.root, self.rows, self.train, self.seed, self.preset = root, rows, train, seed, preset
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def sample(self, i: int, rng: random.Random):
        from PIL import Image
        from tablefind.detect import DPI, STRIDE
        r = self.rows[i]
        img = np.asarray(Image.open(self.root / r["png"]).convert("L"))
        s = img.shape[1] / r["w"]   # pixels per point
        boxes = [(b[0] * s, b[1] * s, b[2] * s, b[3] * s) for b in r["tables"]]
        if self.train and boxes and rng.random() < CROP_SHARE:
            img, boxes = crop_page(img, boxes, s, rng)
        if self.train:
            p = scan_params(rng)
            z = DPI / RENDER_DPI * rng.uniform(0.85, 1.2)
        else:
            p = self.preset or scan_params(rng, clean_share=1.0)
            z = DPI / RENDER_DPI
        out_hw = (max(32, int(round(img.shape[0] * z))), max(32, int(round(img.shape[1] * z))))
        x, boxes = simulate(img, boxes, p, rng, out_hw)
        if self.train:
            u = rng.random()
            k = 1 if u < 0.08 else 3 if u < 0.16 else 2 if u < 0.20 else 0
            if k:
                x, boxes = turn(x, boxes, k)
            if rng.random() < 0.5 and not k:
                x, boxes = x[:, ::-1].copy(), [(x.shape[1] - b[2], b[1], x.shape[1] - b[0], b[3]) for b in boxes]
        inside, core = targets(boxes, x.shape, STRIDE)
        return x, inside, core, boxes

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, self.epoch, i)) if self.train else i)
        x, inside, core, boxes = self.sample(i, rng)
        return x, np.stack([inside, core]), boxes


def collate(batch):
    import torch
    from tablefind.detect import MULT, STRIDE
    H = max(b[0].shape[0] for b in batch)
    W = max(b[0].shape[1] for b in batch)
    H, W = -(-H // MULT) * MULT, -(-W // MULT) * MULT
    X = np.full((len(batch), 1, H, W), 255, np.uint8)
    Y = np.zeros((len(batch), 2, H // STRIDE, W // STRIDE), np.float32)
    M = np.zeros((len(batch), 1, H // STRIDE, W // STRIDE), np.float32)   # real page, not padding
    for k, (x, y, _) in enumerate(batch):
        X[k, 0, :x.shape[0], :x.shape[1]] = x
        Y[k, :, :y.shape[1], :y.shape[2]] = y
        M[k, 0, :y.shape[1], :y.shape[2]] = 1
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M), [b[2] for b in batch]


# ------------------------------------------------------------------ model
def build_model(width: int = 16):
    """U-Net: down to 1/32 (dilated convs there see the whole page), back up
    to 1/4 (STRIDE) with skips. Input gray 0..1, output 2 logit maps."""
    import torch
    import torch.nn as nn

    def cbr(i, o, s=1, d=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False),
                             nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    w = width

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.s1 = nn.Sequential(cbr(1, w, 2), cbr(w, w))                       # 1/2
            self.s2 = nn.Sequential(cbr(w, 2 * w, 2), cbr(2 * w, 2 * w))           # 1/4
            self.s3 = nn.Sequential(cbr(2 * w, 4 * w, 2), cbr(4 * w, 4 * w))       # 1/8
            self.s4 = nn.Sequential(cbr(4 * w, 6 * w, 2), cbr(6 * w, 6 * w))       # 1/16
            self.s5 = nn.Sequential(cbr(6 * w, 8 * w, 2), cbr(8 * w, 8 * w, d=2),
                                    cbr(8 * w, 8 * w, d=4), cbr(8 * w, 8 * w, d=8))  # 1/32
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.d4 = cbr(14 * w, 6 * w)
            self.d3 = cbr(10 * w, 4 * w)
            self.d2 = nn.Sequential(cbr(6 * w, 2 * w), cbr(2 * w, 2 * w))
            self.head = nn.Conv2d(2 * w, 2, 1)

        def forward(self, x):
            e1 = self.s1(x)
            e2 = self.s2(e1)
            e3 = self.s3(e2)
            e4 = self.s4(e3)
            m = self.s5(e4)
            d4 = self.d4(torch.cat([self.up(m), e4], 1))
            d3 = self.d3(torch.cat([self.up(d4), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            return self.head(d2)

    return Net()


def box_f1(pred_boxes, gt_boxes, thr=0.5):
    from tablefind.geometry import iou
    tp = 0
    used = set()
    for b in pred_boxes:
        best, bj = 0.0, -1
        for j, g in enumerate(gt_boxes):
            if j not in used:
                v = iou(b, g)
                if v > best:
                    best, bj = v, j
        if best >= thr:
            tp += 1
            used.add(bj)
    return tp, len(pred_boxes), len(gt_boxes)


def evaluate(model, loader, device):
    import torch
    from tablefind.detect import STRIDE, decode
    model.eval()
    tp = npred = ngt = 0
    with torch.no_grad():
        for X, Y, M, boxes in loader:
            out = torch.sigmoid(model(X.to(device).float() / 255.0)).cpu().numpy()
            for k in range(len(boxes)):
                h, w = int(M[k, 0].sum(1).max()), int(M[k, 0].sum(0).max())
                found = decode(out[k, 0, :h, :w], out[k, 1, :h, :w])
                pb = [(b[0] * STRIDE, b[1] * STRIDE, b[2] * STRIDE, b[3] * STRIDE) for b, _ in found]
                a, b, c = box_f1(pb, boxes[k])
                tp, npred, ngt = tp + a, npred + b, ngt + c
    p, r = tp / max(1, npred), tp / max(1, ngt)
    return 2 * p * r / max(1e-9, p + r), p, r


def fit(args):
    import torch
    from torch.utils.data import DataLoader
    torch.manual_seed(0)
    root = Path(args.pages)
    rows = [json.loads(l) for l in open(root / "index.jsonl", encoding="utf-8")]
    if args.exclude_groups:
        dev = set(json.load(open(args.exclude_groups, encoding="utf-8")))
        rows = [r for r in rows if r["group"] not in dev]
    groups = sorted({r["group"] for r in rows})
    random.Random(0).shuffle(groups)
    val_groups = set(groups[: max(1, len(groups) // 10)])
    tr = [r for r in rows if r["group"] not in val_groups]
    va = [r for r in rows if r["group"] in val_groups]
    print(f"train {len(tr)} pages, val {len(va)} pages ({len(val_groups)} groups)", flush=True)
    sys.path.insert(0, str(ROOT / "bench"))
    from degrade import PRESETS
    typ = dict(PRESETS["poor"], binar=False, lowres=1.0, skew=2.0)
    dtr = PageSet(root, tr, True)
    kw = dict(num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0)
    ltr = DataLoader(dtr, batch_size=args.bs, shuffle=True, drop_last=True, **kw)
    kv = dict(num_workers=4, collate_fn=collate)
    lva = DataLoader(PageSet(root, va, False), batch_size=8, **kv)
    lvp = DataLoader(PageSet(root, va, False, preset=typ), batch_size=8, **kv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.width).to(device)
    print("params", sum(p.numel() for p in model.parameters()), "device", device, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(ltr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    def loss_fn(logit, y, m):
        l = (bce(logit, y) * m).sum() / (m.sum() * 2)
        p = torch.sigmoid(logit) * m
        inter = (p * y).sum((2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
        return l + dice.mean()

    best, best_state = -1.0, None
    for ep in range(args.epochs):
        dtr.epoch = ep
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for X, Y, M, _ in ltr:
            X, Y, M = X.to(device).float() / 255.0, Y.to(device), M.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                logit = model(X)
            loss = loss_fn(logit.float(), Y, M)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        msg = f"epoch {ep + 1}: loss {tot / max(1, n):.4f} {time.time() - t0:.0f}s"
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            f_clean = evaluate(model, lva, device)
            f_poor = evaluate(model, lvp, device)
            f = (f_clean[0] + f_poor[0]) / 2
            msg += (f"  val box-F1 clean {f_clean[0]:.3f} (P {f_clean[1]:.3f} R {f_clean[2]:.3f})"
                    f"  poor {f_poor[0]:.3f} (P {f_poor[1]:.3f} R {f_poor[2]:.3f})")
            if f >= best:
                best = f
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, Path(args.onnx).with_suffix(".pt"))
        print(msg, flush=True)
    model.load_state_dict(best_state)
    export(model.cpu().eval(), args.onnx)
    print(f"best val box-F1 {best:.4f}; exported {args.onnx}")


def export(model, path):
    import torch
    dummy = torch.zeros(1, 1, 800, 608)
    torch.onnx.export(model, dummy, path, input_names=["page"], output_names=["logit"],
                      dynamic_axes={"page": {0: "n", 2: "h", 3: "w"}, "logit": {0: "n", 2: "h4", 3: "w4"}},
                      opset_version=17, dynamo=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("render")
    c.add_argument("manifests", nargs="+")
    c.add_argument("--out", default=str(ROOT / "out" / "det" / "pages"))
    c.add_argument("--workers", type=int, default=12)
    f = sub.add_parser("fit")
    f.add_argument("pages")
    f.add_argument("--epochs", type=int, default=60)
    f.add_argument("--bs", type=int, default=12)
    f.add_argument("--lr", type=float, default=3e-3)
    f.add_argument("--workers", type=int, default=10)
    f.add_argument("--width", type=int, default=16)
    f.add_argument("--eval-every", type=int, default=3)
    f.add_argument("--exclude-groups", default=None, help="JSON list of groups to leave out")
    f.add_argument("--onnx", default=str(ROOT / "tablefind" / "table_pixels.onnx"))
    a = ap.parse_args()
    render(a) if a.cmd == "render" else fit(a)


if __name__ == "__main__":
    main()
