"""Roadmap #072: #008.2's keystreams on runes 1,000-1,199 of the long unsolved segments, and each unsolved word's GP
sum as a book code into #008.2's texts, against word-order shuffles and a planted Urizen control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.mid_window_streams
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import skip_key_decoder as bs
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

START, WIDTH, MIN_SEG = 1_000, 200, 1_200
SHUFFLES = 1_000
CONTROL_TEXT = "Blake, Book of Urizen"

_segs = lp.segments()
_rng = np.random.default_rng(seed=3301)
WINDOWS = []
for _i in lp.UNSOLVED:
    _c = [r for w in _segs[_i][0] for r in w]
    if len(_c) >= MIN_SEG:
        _w = _c[START : START + WIDTH]
        WINDOWS.append((_i, _w, bs.dshuffle(np.array(_w), rng=_rng)))


def _work(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in WINDOWS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def midwindow() -> None:
    """Search every text stream against the mid-window heads of the long unsolved segments."""
    ts = k1.text_streams()
    print(f"#072.1 windows {[i for i, _, _ in WINDOWS]} at runes {START}-{START + WIDTH - 1}; streams {len(ts)}")
    ctrl = k1.controls()["K2"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, ts.items()) for r in rs]
    k1.report(label="#072.1 #008.2 streams on the mid-segment windows", rows=rows, ctrl=ctrl)


def cell(idx: np.ndarray, words: list[list[int]], rng) -> tuple[float, float]:
    """Return the trigram score of the indexed words in order and the best of its word-order shuffles."""
    seqs = [idx] + [rng.permutation(idx) for _ in range(SHUFFLES)]
    arr = np.array([[r for j in s for r in words[j]] for s in seqs])
    sc = d2.MODEL.score_batch(arr)
    return float(sc[0]), float(sc[1:].max())


def book_codes(rng) -> None:
    """Test each unsolved word GP sum as a book code against shuffled word orders."""
    texts = k1.texts()
    sums = {i: np.array([t3.gsum(w) for w in _segs[i][0]]) for i in lp.UNSOLVED if sum(map(len, _segs[i][0])) >= 200}
    plain = [w for w in lp.plain_segments()[3] if w]
    words = texts[CONTROL_TEXT]
    first = {}
    for j, w in enumerate(words):
        first.setdefault(tuple(w), j)
    idx = np.array([first[tuple(w)] for w in plain if tuple(w) in first])
    real, null = cell(idx=idx, words=words, rng=rng)
    ok = real >= k1.HIT and real > null
    print(f"#072.2 control: segment 4's words in {CONTROL_TEXT} {len(idx)} of {len(plain)}; {real:.3f} against shuffle")
    print(f"   max {null:.3f}; passes {ok}")
    rows = []
    for name, ws in texts.items():
        n = len(ws)
        for i, s in sums.items():
            for base in (0, 1):
                for kind in ("mod", "direct"):
                    v = s - base
                    v = v % n if kind == "mod" else v[(v >= 0) & (v < n)]
                    if len(v) < 3:
                        continue
                    real, null = cell(idx=v, words=ws, rng=rng)
                    rows.append((real, null, name, i, f"{kind}, from {base}", len(v)))
    real = np.array([r[0] for r in rows])
    hits = [r for r in rows if r[0] >= k1.HIT and r[0] > r[1]]
    print(f"#072.2 cells {len(rows)} over {len(texts)} texts and segments {list(sums)}; real max {real.max():.3f}")
    print(f"   cells over the line {int((real >= k1.HIT).sum())}; hits (line and every shuffle beaten) {len(hits)}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} (shuffle max {r[1]:.3f}) {r[2]} | segment {r[3]}, {r[4]}, words {r[5]}")
    beat = sum(r[0] > r[1] for r in rows)
    print(f"   cells beating all their shuffles {beat} of {len(rows)} (chance about {len(rows) / (SHUFFLES + 1):.1f})")


def main() -> None:
    """Run the book-code test, then the mid-window stream search."""
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}")
    book_codes(rng=np.random.default_rng(3301))
    midwindow()


if __name__ == "__main__":
    main()
