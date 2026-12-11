"""Roadmap #077: every held text's word and letter book codes under the tiered rule. First-pass survivors of 1,000
shuffles are escalated to one over their tier's Bonferroni threshold in fresh shuffles, stopping at the first tie.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.tiered_book_codes
"""

import math
import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import quoted_in_puzzle as m1
from liber_primus.keysearch.book_codes_and_word_keys import word_sum_book_codes as r74
from liber_primus.keysearch.book_running_keys import mid_window_streams as r72
from liber_primus.keysearch.book_running_keys import sacred_texts_shelves as r76
from liber_primus.keysearch.book_running_keys import untested_books as k2
from liber_primus.keysearch.book_running_keys import zen_buddhism_text as r75
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

ALPHA = 0.01
SHARES = (0.5, 0.25, 0.25)
BATCH = 4_000
TIER1 = (
    "Gibson, Agrippa",
    "Britannica 1911, Chitral to Cincinnati",
    "Guest, Mabinogion",
    "Crowley, Liber AL",
    "Emerson, Self-Reliance",
    "Hofstadter, Gödel, Escher, Bach",
)
TIER2 = (
    "Blake, Marriage of Heaven and Hell + Song of Liberty",
    "2013 KOAN",
    "Zen Buddhism (Peter Pauper 1959)",
    "solved Liber Primus",
    "Tennyson, The Lady of Shalott (1843)",
    "Blake, Europe a Prophecy",
    "Anglo-Saxon rune poem (Dickins 1915)",
)


def raw() -> dict[str, str]:
    """Return the held texts as Latin-letter strings, before transliteration."""
    out = {**k2._ORIGINAL(), **k2.books(), **m1.raw_texts()}
    out["Zen Buddhism (Peter Pauper 1959)"] = r75.zen()
    out["Liber AL (book-of-the-law.com)"] = " ".join(v for _, v in sorted(r75.fetched_verses().items()))
    return out


def tiers() -> list[dict[str, list[list[int]]]]:
    """Return the three tiers' texts as rune words."""
    ts = {k: [w for w in words(text=v) if w] for k, v in raw().items()}
    ts["solved Liber Primus"] = [w for ws in lp.plain_segments() for w in ws]
    ts.update(r76.texts())
    one = {k: ts.pop(k) for k in TIER1}
    two = {k: ts.pop(k) for k in TIER2}
    return [one, two, ts]


def _word_runes(perm: np.ndarray, *, starts: np.ndarray, lens: np.ndarray, flat: np.ndarray) -> np.ndarray:
    ln, st = lens[perm], starts[perm]
    off = np.cumsum(ln, axis=1) - ln
    pos = np.repeat((st - off).ravel(), ln.ravel()).reshape(len(perm), -1) + np.arange(int(ln[0].sum()))
    return flat[pos]


def escalate(level: str, *, idx: np.ndarray, ws: list[list[int]], real: float, need: int, rng) -> tuple[bool, int]:
    """Return whether the cell beats every one of `need` fresh shuffles, and how many were drawn before stopping."""
    flat = np.array([r for w in ws for r in w])
    lens = np.array([len(w) for w in ws])
    starts = np.cumsum(lens) - lens
    done = 0
    while done < need:
        b = min(BATCH, need - done)
        perm = np.array([rng.permutation(idx) for _ in range(b)])
        arr = _word_runes(perm, starts=starts, lens=lens, flat=flat) if level == "word" else flat[perm]
        sc = d2.MODEL.score_batch(arr)
        if (sc >= real).any():
            return False, done + int(np.argmax(sc >= real)) + 1
        done += b
    return True, done


def run_tier(n: int, *, ts: dict[str, list[list[int]]], sums: dict, rng, erng) -> None:
    """Test every text, level and segment cell of a tier and escalate first-pass survivors."""
    cells = []
    for name, ws in ts.items():
        flat = np.array([r for w in ws for r in w])
        for level in ("word", "letter"):
            for i, s in sums.items():
                for way, v in r74.ways(s=s, n=len(ws) if level == "word" else len(flat)).items():
                    if len(v) < 3:
                        continue
                    if level == "word":
                        real, null = r72.cell(idx=v, words=ws, rng=rng)
                    else:
                        real, null = r74.letter_cell(idx=v, flat=flat, rng=rng)
                    cells.append((real, null, name, level, i, way, v))
    thr = ALPHA * SHARES[n - 1] / len(cells)
    need = math.ceil(1 / thr)
    surv = [c for c in cells if c[0] > c[1]]
    print(f"#077 tier {n}: texts {len(ts)}; cells {len(cells)}; threshold {thr:.3g}; escalation shuffles {need}")
    print(f"   first-pass survivors {len(surv)} (expected {len(cells) / (r72.SHUFFLES + 1):.2f})")
    hits = 0
    for real, null, name, level, i, way, v in sorted(surv, key=lambda c: c[1] - c[0]):
        ws = ts[name]
        ok, drawn = escalate(level=level, idx=v, ws=ws, real=real, need=need, rng=erng)
        hit = ok and real >= k1.HIT
        hits += hit
        print(
            f"   {'HIT ' if hit else ''}{real:.3f} (first-pass max {null:.3f}, margin {real - null:.3f}) {name} | "
            f"{level}, segment {i}, {way}, items {len(v)}; escalation {'beat all' if ok else 'tied or lost'} at {drawn}"
        )
    print(f"   hits {hits}")
    sys.stdout.flush()


def main() -> None:
    """Run the controls, then the tiered book-code test on every held text."""
    rng, erng = np.random.default_rng(3301), np.random.default_rng(77)
    print(f"python {sys.version.split()[0]}; alpha {ALPHA}; tier shares {SHARES}; first pass {r72.SHUFFLES}")
    ts = tiers()
    r74.controls(ts={r74.CONTROL: r74.texts()[r74.CONTROL]}, rng=rng)
    segs = lp.segments()
    sums = {i: np.array([t3.gsum(w) for w in segs[i][0]]) for i in lp.UNSOLVED if sum(map(len, segs[i][0])) >= 200}
    for n, tier in enumerate(ts, start=1):
        run_tier(n=n, ts=tier, sums=sums, rng=rng, erng=erng)


if __name__ == "__main__":
    main()
