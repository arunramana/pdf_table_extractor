"""Fine-tune the Table Transformer (TATR v1.1-all structure) on train/tatr_data.py samples.
Needs torch (CUDA if there is a GPU), transformers and timm.

    python train/finetune_tatr.py --data out/ft/synth out/ft/fin --out out/ft/run1 --epochs 4
    python train/export_tatr.py out/ft/run1/tatr_structure_ft.onnx out/ft/run1/best

Every source gets the same share of each epoch. A few hundred samples of each are kept
aside to watch the loss; the checkpoint with the lowest held-out loss is kept.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load(path):
    x = np.asarray(Image.open(path).convert("L"), np.float32) / 255.0
    x = (np.repeat(x[..., None], 3, axis=2) - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def sample(src, rec, aug):
    img = load(Path(src) / f"{rec['name']}.png")
    if aug and random.random() < 0.5:   # smaller renders, as for small tables
        s = random.uniform(0.6, 1.0)
        H, W = img.shape[1:]
        img = torch.nn.functional.interpolate(img[None], size=(max(32, int(H * s)), max(32, int(W * s))),
                                              mode="bilinear", align_corners=False)[0]
    lab = rec["labels"]
    target = {"class_labels": torch.tensor([l[0] for l in lab], dtype=torch.long),
              "boxes": torch.tensor([l[1:] for l in lab], dtype=torch.float32).reshape(-1, 4)}
    return img, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--per-source", type=int, default=3000, help="samples of each source per epoch")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-backbone", type=float, default=2e-6)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--hold", type=int, default=150, help="held-out samples per source")
    a = ap.parse_args()
    from transformers import TableTransformerForObjectDetection
    random.seed(0); torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TableTransformerForObjectDetection.from_pretrained(
        "microsoft/table-transformer-structure-recognition-v1.1-all").to(dev)
    srcs = []
    for d in a.data:
        recs = json.load(open(Path(d) / "labels.json"))
        random.Random(1).shuffle(recs)
        srcs.append((d, recs[a.hold:], recs[:a.hold]))
    bb = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr}, {"params": bb, "lr": a.lr_backbone}], weight_decay=1e-4)
    steps = a.epochs * a.per_source * len(srcs) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def held_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for d, _, hold in srcs:
                for rec in hold:
                    img, t = sample(d, rec, False)
                    o = model(pixel_values=img[None].to(dev), labels=[{k: v.to(dev) for k, v in t.items()}])
                    tot += float(o.loss); n += 1
        model.train()
        return tot / max(1, n)

    best = held_loss()
    print(f"held-out loss before: {best:.4f}", file=log, flush=True)
    print(f"held-out loss before: {best:.4f}", flush=True)
    model.save_pretrained(out / "best")
    step = 0
    for ep in range(a.epochs):
        items = [(d, r) for d, tr, _ in srcs for r in random.sample(tr, min(a.per_source, len(tr)))]
        random.shuffle(items)
        t0, run = time.time(), 0.0
        model.train()
        for i, (d, rec) in enumerate(items):
            img, t = sample(d, rec, True)
            o = model(pixel_values=img[None].to(dev), labels=[{k: v.to(dev) for k, v in t.items()}])
            (o.loss / a.accum).backward()
            run += float(o.loss)
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
            if (i + 1) % 500 == 0:
                msg = f"ep {ep} {i + 1}/{len(items)} loss {run / 500:.4f} {time.time() - t0:.0f}s"
                print(msg, flush=True); print(msg, file=log, flush=True); run = 0.0
        h = held_loss()
        msg = f"epoch {ep} held-out loss {h:.4f} (best {best:.4f})"
        print(msg, flush=True); print(msg, file=log, flush=True)
        model.save_pretrained(out / f"ep{ep}")
        if h < best:
            best = h
            model.save_pretrained(out / "best")


if __name__ == "__main__":
    main()
