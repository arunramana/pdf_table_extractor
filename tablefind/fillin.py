"""Fix OCR words read with low confidence, with a small language model (optional).

On a scanned table, OCR misreads some words ("m8lions", "Tota1"). For each
word the recogniser was unsure of, this asks a small text-only language model
(Qwen2.5-0.5B, int8 ONNX, CPU) which spelling fits the table best, given the
table's text so far and the rest of the word's line. The choices are limited
to spellings close to what the OCR read:

  * the OCR's own reading, letters that OCR often confuses swapped (0/O, 1/l/I,
    5/S, 8/B, rn/m, ...), and the model's own guesses for the word;
  * at most about a third of the characters may change;
  * numbers keep their digits: only the format may change (separators,
    decimal point, sign, %, brackets), and a letter may become the digit it
    looks like (O -> 0, l -> 1). A digit is never changed, added or dropped.

A new spelling is kept only if the model prefers it by a clear margin
(MARGIN, in nats, plus EDIT_COST for each changed character).

The model is not shipped in the package (about 500 MB). Put model_int8.onnx and
tokenizer.json from onnx-community/Qwen2.5-0.5B in ~/.cache/tablefind/lm/ or
point TABLEFIND_LM at that folder. Needs onnxruntime and tokenizers.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

CONF = float(os.environ.get("TABLEFIND_FILL_CONF", "0.9"))      # words below this are looked at
MARGIN = float(os.environ.get("TABLEFIND_FILL_MARGIN", "2.0"))   # nats a new spelling must win by
EDIT_COST = float(os.environ.get("TABLEFIND_FILL_EDIT", "1.0"))  # extra nats for each changed character
MAX_WORDS = int(os.environ.get("TABLEFIND_FILL_MAX", "20"))       # per table, least sure first
SUFFIX_CHARS = 16      # right context scored with each candidate
MAX_CANDS = 6          # spellings scored per word
GUESSES = 3            # the model's own guesses per word
N_LAYERS, N_KV, HEAD = 24, 2, 64

# characters OCR mixes up (both directions are tried)
CONFUSE = [("0", "O"), ("0", "o"), ("1", "l"), ("1", "I"), ("1", "i"), ("l", "I"), ("1", "|"), ("5", "S"),
           ("5", "s"), ("8", "B"), ("2", "Z"), ("6", "b"), ("9", "g"), ("4", "A"), ("7", "T"), ("rn", "m"),
           ("cl", "d"), ("vv", "w"), ("c", "e"), ("u", "n"), ("h", "b"), ("a", "o"), ("f", "t"), ("i", "j"),
           (",", "."), (".", ","), ("'", ","), ("-", "~"), ("$", "S"), ("%", "#")]
LOOKS_DIGIT = {"O": "0", "o": "0", "D": "0", "Q": "0", "l": "1", "I": "1", "i": "1", "|": "1", "!": "1",
               "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "b": "6", "G": "6", "g": "9", "q": "9", "T": "7"}
FORMAT = set(",.%$€£()-−–+ /:'")

_LM = None


# ----------------------------------------------------------------- the model
class LM:
    def __init__(self, folder: Path, threads: int = 1):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(folder / "model_int8.onnx"), o, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.keep_input = any(i.name == "keep" for i in self.s.get_inputs())   # train/lm_keep_last.py
        self.calls = 0

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids if text else []

    def dec(self, ids) -> str:
        return self.tok.decode(list(ids))

    def run(self, ids, past=None, mask=None, keep: int = 1):
        """ids: B x n token ids (same n); past: per-layer (key, value) list or None.
        Returns (log-probs B x keep x V for the last `keep` positions, new past)."""
        ids = np.asarray(ids, np.int64)
        B, n = ids.shape
        P = 0 if past is None else past[0].shape[2]
        if mask is None:
            mask = np.ones((B, n), np.int64)
        feed = {"input_ids": ids,
                "attention_mask": np.concatenate([np.ones((B, P), np.int64), mask], axis=1),
                "position_ids": np.tile(np.arange(P, P + n, dtype=np.int64), (B, 1))}
        if self.keep_input:
            feed["keep"] = np.array([min(keep, n)], np.int64)
        for l in range(N_LAYERS):
            feed[f"past_key_values.{l}.key"] = past[2 * l] if past else np.zeros((B, N_KV, 0, HEAD), np.float32)
            feed[f"past_key_values.{l}.value"] = past[2 * l + 1] if past else np.zeros((B, N_KV, 0, HEAD), np.float32)
        out = self.s.run(None, feed)
        self.calls += 1
        lg = out[0][:, -min(keep, n):]
        lg = lg - lg.max(axis=-1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(axis=-1, keepdims=True))
        return lp, out[1:]


def model_dir() -> Path:
    p = os.environ.get("TABLEFIND_LM")
    return Path(p) if p else Path.home() / ".cache" / "tablefind" / "lm"


def lm():
    """The language model, or None if its files, onnxruntime or tokenizers are missing."""
    global _LM
    if _LM is None:
        try:
            d = model_dir()
            if not (d / "model_int8.onnx").exists():
                raise FileNotFoundError(d)
            _LM = LM(d, int(os.environ.get("TABLEFIND_LM_THREADS", "1")))
        except Exception:  # noqa: BLE001
            _LM = False
    return _LM or None


def available() -> bool:
    return lm() is not None


class Stream:
    """Text fed to the model left to right; keeps its cache and the log-probs
    of the next token, so candidates can branch off at any point."""

    def __init__(self, m: LM, text: str):
        self.m, self.past, self.last = m, None, None
        self.feed(text)

    def feed(self, text: str):
        ids = self.m.enc(text)
        for k in range(0, len(ids), 96):
            lp, self.past = self.m.run([ids[k:k + 96]], self.past)
            self.last = lp[0, -1]

    def score(self, conts: list[str]) -> list[float]:
        """Log-probability of each continuation after the current text."""
        toks = [self.m.enc(c) for c in conts]
        n = max(len(t) for t in toks)
        B = len(toks)
        ids = np.zeros((B, n), np.int64)
        mask = np.zeros((B, n), np.int64)
        for b, t in enumerate(toks):
            ids[b, :len(t)] = t
            mask[b, :len(t)] = 1
        past = [np.repeat(p, B, axis=0) for p in self.past]
        lp, _ = self.m.run(ids, past, mask, keep=n)
        out = []
        for b, t in enumerate(toks):
            s = self.last[t[0]] if t else 0.0
            for k in range(1, len(t)):
                s += lp[b, k - 1, t[k]]
            out.append(float(s))
        return out

    def guesses(self, k: int, max_tokens: int) -> list[str]:
        """The model's own k likeliest next words (beam on the first token, then greedy)."""
        first = np.argsort(-self.last)[:k]
        past = [np.repeat(p, k, axis=0) for p in self.past]
        seqs = [[int(t)] for t in first]
        cur = np.array([[int(t)] for t in first], np.int64)
        for _ in range(max_tokens - 1):
            lp, past = self.m.run(cur, past)
            nxt = lp[:, -1].argmax(axis=-1)
            for b in range(k):
                seqs[b].append(int(nxt[b]))
            cur = nxt[:, None].astype(np.int64)
            if all(re.search(r"\S\s|[|\n]", self.m.dec(s)) for s in seqs):
                break
        out = []
        for s in seqs:
            w = self.m.dec(s).lstrip(" ")
            w = re.split(r"[\s|]", w, maxsplit=1)[0] if w else ""
            if w:
                out.append(w)
        return out


# --------------------------------------------------------------- candidates
def _edits(a: str, b: str) -> int:
    """Levenshtein distance."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _digits(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit())


def _numeric(s: str) -> bool:
    """Mostly digits (a number, maybe misread), not a word with a stray digit."""
    al = [ch for ch in as_number(s) if ch.isalnum()]
    return bool(al) and sum(ch.isdigit() for ch in al) * 2 >= len(al)


def as_number(ocr: str) -> str:
    """The OCR'd number with look-alike letters read as digits: inside the
    number any look-alike (3O5 -> 305); at either end only O, o, l, I, |
    (an S at the start may as well be a $, a trailing s a plural)."""
    s = list(ocr)
    for _ in range(len(s)):
        done = True
        for i, ch in enumerate(s):
            if ch not in LOOKS_DIGIT:
                continue
            left, right = _near_digit("".join(s), i, -1), _near_digit("".join(s), i, 1)
            if (left and right) or ((left or right) and ch in "OolI|"):
                s[i] = LOOKS_DIGIT[ch]
                done = False
        if done:
            break
    return "".join(s)


def number_ok(ocr: str, cand: str) -> bool:
    """Numbers keep their digits. For a number, only format characters may
    change (separators, sign, %, $ for a leading S), and look-alike letters may
    become digits (as_number). For a word with a stray digit (Tota1), digits
    may turn into letters but no digit is added or changed."""
    if not any(ch.isdigit() for ch in ocr + cand):
        return True
    if not _numeric(ocr):   # a word with a digit in it (EC8, B2B): its digits stay where they are
        return [(i, ch) for i, ch in enumerate(ocr) if ch.isdigit()] ==             [(i, ch) for i, ch in enumerate(cand) if ch.isdigit()] and len(ocr) == len(cand) or             (_digits(ocr) == _digits(cand) and not _digits(ocr) == "")
    ref = as_number(ocr)
    if _digits(cand) != _digits(ref):
        return False
    letters = lambda x: "".join(ch for ch in x if not ch.isdigit() and ch not in FORMAT)
    lr, lc = letters(ref), letters(cand)
    if lr[:1] in ("S", "s") and cand[:1] == "$":     # $ read as S
        lr = lr[1:]
    # decimal point and thousands separators stay: swapping them changes the
    # number (12.845 vs 12,845), and the dev scans showed the model flipping them
    seps = lambda x: [(i, ch) for i, ch in enumerate(_digits_and_seps(x)) if ch in ".,"]
    return lc == lr and seps(cand) == seps(ref)


def _digits_and_seps(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit() or ch in ".,")


def _near_digit(s: str, i: int, step: int) -> bool:
    """Is there a digit next to s[i] in direction step, skipping one format character?"""
    j = i + step
    if 0 <= j < len(s) and s[j] in FORMAT:
        j += step
    return 0 <= j < len(s) and s[j].isdigit()


def changes(ocr: str, cand: str) -> int:
    """Characters changed; for a number, look-alike letters read as digits are free."""
    return _edits(as_number(ocr) if _numeric(ocr) else ocr, cand)


def allowed(ocr: str, cand: str) -> bool:
    if not cand or cand == ocr or re.search(r"[\s|]", cand):
        return False
    if changes(ocr, cand) > max(1, round(len(ocr) / 3)):
        return False
    return number_ok(ocr, cand)


def confusions(w: str) -> set[str]:
    out = set()
    for a, b in CONFUSE:
        for x, y in ((a, b), (b, a)):
            i = w.find(x)
            while i >= 0:
                out.add(w[:i] + y + w[i + len(x):])
                i = w.find(x, i + 1)
    # every look-alike letter of a number to its digit at once
    if _numeric(w):
        out.add(as_number(w))
        if w[:1] in "Ss":
            out.add("$" + as_number(w[1:]))
    return out


# --------------------------------------------------------------- the table
def _render(P, seps):
    """The table as text, one visual line per line, ' | ' between columns.
    Returns (pieces, word index of each piece or None)."""
    pieces = []
    for ln in P["lines"]:
        prev = None
        for w in ln:
            if prev is not None:
                cut = any(prev.x1 <= s <= w.x0 for s in seps)
                pieces.append((" |" if cut else "", None))
            pieces.append((" " + w.text, w))
            prev = w
        pieces.append(("\n", None))
    return pieces


def fill_table_words(pd, box, model=None, margin: float | None = None, log: list | None = None) -> int:
    """Correct the low-confidence OCR words of the table at `box` in place
    (pd.words). Returns the number of words changed. `log`, if given, gets
    (page word, OCR text, best other spelling, its gain in nats) for every
    word looked at, changed or not."""
    margin = MARGIN if margin is None else margin
    m = model or lm()
    if m is None:
        return 0
    from . import structure_learned as L
    P = L.prep(pd, box)
    if P is None:
        return 0
    unsure = [w for ln in P["lines"] for w in ln
              if w.ocr and w.conf is not None and w.conf < CONF and re.search(r"\w", w.text)]
    if not unsure:
        return 0
    keep = set(id(w) for w in sorted(unsure, key=lambda w: w.conf)[:MAX_WORDS])
    try:
        from . import structure_net as N
        seps, _ = N.layout_blend(P) if N.session() is not None else L.layout(P)
    except Exception:  # noqa: BLE001
        seps = []
    # P's words are copies (font boxes); the page's own words are what we change
    orig = {}
    for w in pd.words:
        orig.setdefault((round(w.x0, 2), round(w.x1, 2), w.text), w)
    pieces = _render(P, seps)
    st = Stream(m, "Table read from a scanned page:\n")
    pending = ""
    changed = 0
    for k, (text, w) in enumerate(pieces):
        if w is None or id(w) not in keep:
            pending += text
            continue
        st.feed(pending)
        pending = ""
        o = w.text
        suffix = "".join(t for t, _ in pieces[k + 1:])[:SUFFIX_CHARS]
        cands = {c for c in st.guesses(GUESSES, min(3, len(m.enc(" " + o)) + 1)) if allowed(o, c)}
        conf = sorted((c for c in confusions(o) if allowed(o, c)), key=lambda c: (changes(o, c), c))
        cands |= set(conf[:MAX_CANDS - len(cands)])
        best = o
        if cands:
            cl = [o] + sorted(cands)
            sc = st.score([" " + c + suffix for c in cl])
            base = sc[0]
            gain = [s - base - EDIT_COST * changes(o, c) for c, s in zip(cl, sc)]
            gain[0] = -1e9
            j = int(np.argmax(gain))
            if log is not None:
                log.append((orig.get((round(w.x0, 2), round(w.x1, 2), o)), o, cl[j], gain[j]))
            if gain[j] > margin:
                best = cl[j]
        if best != o:
            ow = orig.get((round(w.x0, 2), round(w.x1, 2), o))
            if ow is not None:
                ow.text = best
                ow.conf = None   # changed once; leave it
                changed += 1
        pending += " " + best
    return changed
