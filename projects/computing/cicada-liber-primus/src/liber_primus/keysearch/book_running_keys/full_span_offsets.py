"""Roadmap #012: #008.2's running keys over every offset. e4.search scans the first 65,536 offsets of a stream, so
longer texts are cut into 65,536-offset windows searched the same way, on real and permuted ciphertext. GEB's koan
span runs as its own text, with and without Dialogue speaker labels, and its sentences run as #008.3 repeating keys.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.full_span_offsets
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.artefact_keys import quoted_in_puzzle as m1
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

BOOKS = {
    "Hofstadter, Gödel, Escher, Bach": "geb.txt",
    "Crowley, Liber Aleph": "liber_aleph.txt",
    "Gibson, Agrippa": "agrippa.txt",
}
KOAN_LINES = (11_362, 13_457)  # A Mu Offering's title to the line before CHAPTER X, 1-based in raw/keytexts/geb.txt
EXTRA = 600  # key runes past a window's last offset, enough for a 200-rune head under the skip rule
DEEP = 1_000_000


def koan_span() -> str:
    """Return the lines of the GEB koan span as one text."""
    lines = (k1.KT / "geb.txt").read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[KOAN_LINES[0] - 1 : KOAN_LINES[1]])


def all_texts() -> dict[str, str]:
    """Return every round #008, book and round #010 text, plus the two koan-span texts."""
    out = dict(m1._ORIGINAL_TEXTS())
    out |= {name: (k1.KT / f).read_text(encoding="utf-8") for name, f in BOOKS.items()}
    out |= {k: v for k, v in m1.raw_texts().items() if k not in out}
    span = koan_span()
    out["GEB koan span"] = span
    out["GEB koan span, no speaker labels"] = re.sub(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)?\s*:", " ", span)
    return out


def streams() -> dict[str, np.ndarray]:
    """Return #008.2's streams of texts longer than one window, and of the koan span at any length."""
    out = {}
    for name, text in all_texts().items():
        ws = [w for w in words(text) if w]
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for t, k in k1.transforms(ws=w).items():
                if len(k) > e4.SPAN + e4.PRE or name.startswith("GEB koan"):
                    out[f"{name}{direction} :: {t}"] = k.astype(np.int64)
    return out


def window_search(c: list[int], *, k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Return e4.search's best over consecutive 65,536-offset windows, offsets reported in the whole stream."""
    best = (-99.0, "")
    for start in range(0, max(1, len(k) - e4.PRE), e4.SPAN):
        sc, desc = e4.search(c=c, k=k[start : start + e4.SPAN + EXTRA], model=model)
        if sc > best[0]:
            best = (sc, f"window {start} {desc}")
    return best


def _work(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = window_search(c=c, k=k, model=d2.MODEL)
        null, _ = window_search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def koan_keys() -> dict[str, list[int]]:
    """Return the sentences of the koan span as repeating key rune lists."""
    out = {}
    for s in re.split(r"[.!?;]", koan_span()):
        r = [x for w in words(s) for x in w]
        if 3 <= len(r) <= 60:
            out.setdefault("|" + lp.latin(r).replace(" ", ""), r)
    return out


def deep_control() -> float:
    """Plant a head at a deep offset of GEB and return the score the windowed search recovers."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    m = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    ws = [w for w in words((k1.KT / "geb.txt").read_text(encoding="utf-8")) if w]
    k = k1.transforms(ws=ws)["phi(prime)"].astype(np.int64)
    c = k1.encipher(plain=plain[3][: k1.HEAD], k=k, off=DEEP)
    return window_search(c=c, k=k, model=m)[0]


def main() -> None:
    """Run the deep control and the windowed search on every running-key stream and the koan keys."""
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)} (200-rune heads); window {e4.SPAN}")
    ss = streams()
    print(f"streams {len(ss)}; windows {sum(-(-(len(k) - e4.PRE) // e4.SPAN) for k in ss.values())}")
    deep = deep_control()
    ctrl = k1.controls()
    print(f"controls: deep (GEB φ(prime) at {DEEP}) {deep:.3f}, reaches line {deep >= k1.HIT}; {ctrl}", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        kk = koan_keys()
        rows = [r for rs in pool.map(k1._work_cyclic, kk.items(), chunksize=16) for r in rs]
        k1.report(label=f"K′ GEB koan-span sentences as repeating keys ({len(kk)})", rows=rows, ctrl=ctrl["K3"])
        rows = [r for rs in pool.map(_work, ss.items()) for r in rs]
        koan = [r for r in rows if r[2].startswith("GEB koan")]
        k1.report(label="K′ GEB koan span as keystreams", rows=koan, ctrl=deep)
        k1.report(label="K′ every long text over every offset", rows=rows, ctrl=deep)


if __name__ == "__main__":
    main()
