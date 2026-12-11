"""Roadmap #074.2: each unsolved word's GP sum as a book code into the seven held texts #072.2 left out, at word level
(#072.2's four index ways) and at letter level (one rune per word), against word-order shuffles and Urizen controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.word_sum_book_codes
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import quoted_in_puzzle as m1
from liber_primus.keysearch.book_running_keys import mid_window_streams as r72
from liber_primus.keysearch.book_running_keys import untested_books as k2
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

CONTROL = "Blake, Book of Urizen"


def texts() -> dict[str, list[list[int]]]:
    """Return the seven texts and Urizen as rune words."""
    raw = {**k2.books(), **m1.raw_texts()}
    return {k: [w for w in words(text=v) if w] for k, v in raw.items()}


def ways(s: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Return the four ways of turning word sums into indices of a text of n units."""
    out = {}
    for base in (0, 1):
        v = s - base
        out[f"mod, from {base}"] = v % n
        out[f"direct, from {base}"] = v[(v >= 0) & (v < n)]
    return out


def letter_cell(idx: np.ndarray, *, flat: np.ndarray, rng) -> tuple[float, float]:
    """Return the trigram score of the indexed runes in order and the best of its shuffles."""
    arr = np.array([flat[idx]] + [flat[rng.permutation(idx)] for _ in range(r72.SHUFFLES)])
    sc = d2.MODEL.score_batch(arr)
    return float(sc[0]), float(sc[1:].max())


def controls(ts, rng) -> None:
    """Plant book-code controls from the Urizen text and check the test recovers them."""
    plain = [w for w in lp.plain_segments()[3] if w]
    ws = ts[CONTROL]
    first = {}
    for j, w in enumerate(ws):
        first.setdefault(tuple(w), j)
    idx = np.array([first[tuple(w)] for w in plain if tuple(w) in first])
    real, null = r72.cell(idx=idx, words=ws, rng=rng)
    ok = real >= k1.HIT and real > null
    print(f"#074.2 word control: {len(idx)} of {len(plain)} words; {real:.3f}, shuffle max {null:.3f}; passes {ok}")
    flat = np.array([r for w in ws for r in w])
    runes = [r for w in plain for r in w][: len(idx)]
    idx = np.array([rng.choice(np.flatnonzero(flat == r)) for r in runes])
    real, null = letter_cell(idx=idx, flat=flat, rng=rng)
    ok = real >= k1.HIT and real > null
    print(f"#074.2 letter control: {len(idx)} runes; {real:.3f}, shuffle max {null:.3f}; passes {ok}")


def main() -> None:
    """Run the controls, then the word-sum book-code test against shuffled word orders."""
    rng = np.random.default_rng(3301)
    ts = texts()
    segs = lp.segments()
    sums = {i: np.array([t3.gsum(w) for w in segs[i][0]]) for i in lp.UNSOLVED if sum(map(len, segs[i][0])) >= 200}
    print(f"python {sys.version.split()[0]}; shuffles {r72.SHUFFLES}; texts {[k for k in ts if k != CONTROL]}")
    controls(ts=ts, rng=rng)
    for level in ("word", "letter"):
        rows = []
        for name, ws in ts.items():
            if name == CONTROL:
                continue
            flat = np.array([r for w in ws for r in w])
            for i, s in sums.items():
                for way, v in ways(s=s, n=len(ws) if level == "word" else len(flat)).items():
                    if len(v) < 3:
                        continue
                    if level == "word":
                        real, null = r72.cell(idx=v, words=ws, rng=rng)
                    else:
                        real, null = letter_cell(idx=v, flat=flat, rng=rng)
                    rows.append((real, null, name, i, way, len(v)))
        real = np.array([r[0] for r in rows])
        hits = [r for r in rows if r[0] >= k1.HIT and r[0] > r[1]]
        beat = sum(r[0] > r[1] for r in rows)
        over = int((real >= k1.HIT).sum())
        print(f"#074.2 {level} level: cells {len(rows)}; real max {real.max():.3f}; over the line {over}")
        print(f"   beat every shuffle {beat} (chance about {len(rows) / (r72.SHUFFLES + 1):.1f}); hits {len(hits)}")
        for r in sorted(rows, key=lambda r: -r[0])[:5]:
            print(f"   {r[0]:.3f} (shuffle max {r[1]:.3f}) {r[2]} | segment {r[3]}, {r[4]}, items {r[5]}")


if __name__ == "__main__":
    main()
