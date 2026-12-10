"""Small helpers shared by several modules.

NUM_RE is a model input: the shipped models were trained with exactly this
pattern, so changing it means retraining them.
"""

from __future__ import annotations

import re

import numpy as np

# A word that is a number: optional currency or "(", sign, digits with . and
# , separators, optional "%" and ")". Used as a feature by nn, refine,
# structure_learned and structure_net.
NUM_RE = re.compile(r"^[\$€£(]*[-–+]?[\d.,]+%?\)?$")


def inside(w, box, pad: float = 1.0) -> bool:
    """Whether word `w`'s centre lies in `box` (x0, top, x1, bottom) grown by `pad`."""
    cx, cy = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def words_in(pd, box, pad: float = 1.0) -> list:
    """The words of page `pd` whose centre lies in `box` grown by `pad`."""
    return [w for w in pd.words if inside(w, box, pad)]


def runs(mask) -> list[tuple[int, int]]:
    """(start, end) of each run of True in a 1-d bool array, end exclusive."""
    d = np.diff(np.concatenate(([0], np.asarray(mask).astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def onnx_session(path, threads: int = 1):
    """A CPU onnxruntime session for the model at `path`."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
