"""Roadmap #015.1: a rune-for-rune cipher keeps word separators, so the unsolved pages' word lengths identify their
plaintext whatever the key. Every local text, in Gematria Primus runes, is scanned for a window of 40 words matching
a segment's lengths at 36 or more places. Null: the unsolved sequences reversed. Control: the solved segments.
Usage: lab.py run cicada-liber-primus liber_primus.plaintext.word_length_scan
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

WINDOW = 40
NEED = 36
SEED = 8  # pigeonhole: 36 matches in 40 words with at most 4 mismatches leave an exact run of at least 8
CAP = 15
C3 = k1.RAW / "cicada3301"
TRANSLATION = k1.RAW / "iddqd" / "liber-primus__translation" / "liber-primus__translation.txt"


def corpus() -> dict[str, str]:
    """Return every local text by name, with the published translation."""
    out = {p.name: k1.gut(p.name) for p in sorted((k1.RAW / "gutenberg").glob("pg*.txt"))}
    out |= {p.name: p.read_text(encoding="utf-8") for p in sorted(k1.KT.glob("*.txt"))}
    out |= {p.name: k1._strip_html(p.read_text(encoding="latin-1")) for p in sorted(k1.KT.glob("*.htm*"))}
    out |= {p.name: p.read_text(encoding="utf-8") for p in sorted(C3.glob("*.md"))}
    out["LP translation"] = re.sub(r"^[\d.+]+\s*", "", TRANSLATION.read_text(encoding="utf-8"), flags=re.M)
    return out


def lengths(text: str) -> np.ndarray:
    """Return the capped rune word lengths of a text."""
    return np.minimum([len(w) for w in e6.words(text) if w], CAP)


def keys(a: np.ndarray) -> np.ndarray:
    """Return the base-16 code of each SEED-word run starting at each position."""
    v = np.lib.stride_tricks.sliding_window_view(a.astype(np.int64), SEED)
    return (v * (16 ** np.arange(SEED - 1, -1, -1))).sum(axis=1)


def scan(seq: np.ndarray, big: np.ndarray, bk: np.ndarray, order: np.ndarray) -> tuple[int, int, int]:
    """Return the best window's match count, its start in seq and its start in big."""
    best = (0, -1, -1)
    if len(seq) < WINDOW:
        return best
    sk = keys(seq)
    lo, hi = np.searchsorted(bk[order], sk, "left"), np.searchsorted(bk[order], sk, "right")
    diags = {int(order[x]) - i for i in range(len(sk)) for x in range(lo[i], hi[i])}
    for d in diags:
        i0, i1 = max(0, -d), min(len(seq), len(big) - d)
        m = (seq[i0:i1] == big[i0 + d : i1 + d]).astype(int)
        if len(m) < WINDOW:
            continue
        w = np.convolve(m, np.ones(WINDOW, int), "valid")
        j = int(w.argmax())
        if w[j] > best[0]:
            best = (int(w[j]), i0 + j, i0 + j + d)
    return best


def main() -> None:
    """Scan the whole corpus for windows matching the control, null and unsolved word lengths."""
    texts = corpus()
    parts, names = [], []
    for name, t in texts.items():
        a = lengths(t)
        parts += [a, np.zeros(SEED, int)]  # zero lengths never occur in the pages, so no seed spans two texts
        names += [name] * (len(a) + SEED)
    big = np.concatenate(parts)
    bk = keys(big)
    order = np.argsort(bk, kind="stable")
    print(f"python {sys.version.split()[0]}; corpus {len(texts)} texts, {len(big)} words; hit at {NEED}/{WINDOW}")
    segs = lp.segments()
    for label, idx, rev in (
        ("control, solved", [i for i in range(len(segs)) if i not in lp.UNSOLVED], False),
        ("null, unsolved reversed", lp.UNSOLVED, True),
        ("unsolved", lp.UNSOLVED, False),
    ):
        top = 0
        for i in idx:
            seq = np.minimum([len(w) for w in segs[i][0]], CAP)
            seq = seq[::-1] if rev else seq
            score, at, pos = scan(seq=np.asarray(seq), big=big, bk=bk, order=order)
            top = max(top, score)
            where = f"{names[pos]} word {pos}" if pos >= 0 else "no seed"
            hit = " HIT" if score >= NEED else ""
            print(
                f"{label} segment {i} ({len(seq)} words): best {score}/{WINDOW} at word {at}, {where}{hit}", flush=True
            )
        print(f"{label}: max {top}/{WINDOW}")


if __name__ == "__main__":
    main()
