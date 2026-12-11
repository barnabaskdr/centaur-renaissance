"""Round #427: words as base-29 integers under the named streams: each word's digits are unkeyed at every offset,
scored for a Gematria-smooth integer or a base-27 dictionary word, and a Viterbi walk over offsets absorbs the
skips.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.words_as_integers
"""

import itertools
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.signature_integers import digits
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import OFFSETS
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.statistics.prime_numerology.word_as_integer import PV, number
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import ENGLISH, tokens

WORDS, TOPWORDS, PENALTY = 60, 20000, 1.0
LENGTHS = (3, 4, 5)
LIMIT = lp.N ** max(LENGTHS)
FORMS = tuple(itertools.product(("prime product", "base 27"), ("high first", "low first")))


@cache
def table(form: str) -> tuple[np.ndarray, dict[int, float]]:
    """Which integers below LIMIT read as a word, and each digit count's weight, minus the log of its chance rate."""
    t = np.zeros(LIMIT, dtype=bool)
    if form == "prime product":
        t[1] = True
        for p in PV:
            for _ in range(24):
                t[np.flatnonzero(t[: (LIMIT - 1) // p + 1]) * p] = True
    else:
        counts: Counter = Counter()
        for name in ENGLISH:
            counts.update(
                tokens((lp.RAW / "gutenberg" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore"))[0]
            )
        for w, _ in counts.most_common(TOPWORDS):
            if (n := number(w, form)) < LIMIT:
                t[n] = True
    return t, {n: float(-np.log(t[lp.N ** (n - 1) : lp.N**n].mean())) for n in LENGTHS}


def score(words: list[list[int]], k: np.ndarray, sign: int, form: tuple[str, str]) -> tuple[float, int]:
    """Return the best Viterbi score and offset of the words unkeyed under a stream and form."""
    t, weight = table(form[0])
    size, at = OFFSETS, 0
    best, n = np.zeros(size), len(k)
    for word in words:
        ln = len(word)
        gain = np.zeros(size)
        if ln in weight:
            power = lp.N ** np.arange(ln)[:: -1 if form[1] == "high first" else 1]
            lead = int(np.argmax(power))
            idx = (np.arange(size)[:, None] + at + np.arange(ln)) % n
            d = (np.array(word) - sign * k[idx]) % lp.N
            gain = np.where(t[d @ power] & (d[:, lead] > 0), weight[ln], 0.0)
        one = np.r_[-np.inf, best[:-1]] - PENALTY
        two = np.r_[-np.inf, -np.inf, best[:-2]] - 2 * PENALTY
        best = gain + np.maximum(best, np.maximum(one, two))
        at += ln
    return float(best.max()), int(best.argmax())


def _work(item: tuple) -> list[tuple]:
    i, words, nulls, ks = item
    out = []
    for form, (name, k), sign in itertools.product(FORMS, ks.items(), (1, -1)):
        real = score(words, k, sign, form)
        out.append((real[0], max(score(w, k, sign, form)[0] for w in nulls), f"{form} {name} {sign:+d}", i, real[1]))
    return out


def encode(ws: list[str], *, form: tuple[str, str]) -> list[list[int]]:
    """Return the base-29 digit lists of words under a number form and digit order."""
    out = []
    for w in ws:
        d = digits(n=number(w, form[0])) or [0]
        out.append(d[::-1] if form[1] == "high first" else d)
    return out


def split(flat: list[int], lengths: list[int]) -> list[list[int]]:
    """Split a flat rune list into word lists of the given lengths."""
    cut = np.cumsum(lengths)[:-1]
    return [x.tolist() for x in np.split(np.array(flat), cut)]


def main() -> None:
    """Run the controls and the words-as-integers search on the heads and nulls."""
    rng = np.random.default_rng(427)
    ks = keys()
    segs = lp.segments()
    heads = []
    for i, _, _ in d2.CIPHERS:
        ws = segs[i][0][:WORDS]
        lengths = [len(w) for w in ws]
        flat = np.array([r for w in ws for r in w])
        heads.append((i, ws, [split(dshuffle(flat, rng=rng), lengths) for _ in range(4)]))
    print(f"python {sys.version.split()[0]}; head runes {[sum(map(len, w)) for _, w, _ in heads]}", flush=True)
    for name in ("prime product", "base 27"):
        print(f"{name} weights {np.round(list(table(name)[1].values()), 2)}", flush=True)
    text = [lp.latin(w) for seg in lp.plain_segments() for w in seg]
    prose = tokens((lp.RAW / "gutenberg" / "pg1342.txt").read_text(encoding="utf-8", errors="ignore"))[0]
    for form in FORMS:
        runs = []
        for n in range(10):
            src = text if n % 2 else prose
            at = int(rng.integers(0, len(src) - WORDS))
            ws = encode(src[at : at + WORDS], form=form)
            off = int(rng.integers(0, 4000))
            c = k1.encipher([x for w in ws for x in w], k=ks["phi(p_n)"], off=off)
            runs.append(score(split(c, [len(w) for w in ws]), ks["phi(p_n)"], 1, form)[0])
        chance = [score(w, ks["phi(p_n)"], 1, form)[0] for _, _, ns in heads for w in ns]
        print(f"controls {form}: {sorted(round(r, 1) for r in runs)}; permuted max {max(chance):.1f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, w, n, ks) for i, w, n in heads]) for r in part]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.2f}; null max {null.max():.2f}", flush=True)
    for r in sorted(rows, key=lambda x: -x[0])[:5]:
        print(f"  {r[0]:.2f} (null {r[1]:.2f}) {r[2]} segment {r[3]} offset {r[4]}", flush=True)


if __name__ == "__main__":
    main()
