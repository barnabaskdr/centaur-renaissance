"""Round #433: word-level CBC: each word enters the stream at a free base plus the index or prime-value sum of the
previous cipher word or of all earlier ones, skips inside words only; φ(p_n), p_n and the primers on the heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.word_level_cbc
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM, dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

PV = np.array(lp.primes(lp.N))
FORMS = list(itertools.product(("index", "prime"), ("previous", "running")))


def entries(words: list[list[int]], *, form: tuple[str, str]) -> list[int]:
    """Each word's entry point before the base, from the words before it."""
    out, total, last = [], 0, 0
    for w in words:
        out.append(total if form[1] == "running" else last)
        last = int(sum(w) if form[0] == "index" else PV[w].sum())
        total += last
    return out


def decrypt(words: list[list[int]], *, at: list[int], k: np.ndarray, sign: int, model: lp.NGram) -> tuple[float, tuple]:
    """Decrypt words by beam, each word entering the stream at its chained position."""
    beams, last, n = [(0.0, ())], None, len(k)
    for w, start in zip(words, at, strict=True):
        states = [(sc, start, p) for sc, p in beams]
        for ci in w:
            nxt = []
            for sc, j, p in states:
                opts = [((ci - sign * int(k[j % n])) % lp.N, j + 1)]
                if last is not None and ci != last:
                    q = (ci - sign * int(k[(j + 1) % n])) % lp.N
                    if (q + sign * int(k[j % n])) % lp.N == last:
                        opts.append((q, j + 2))
                for r, j2 in opts:
                    inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                    nxt.append((sc + float(inc), j2, (*p, r)))
            states = sorted(nxt, key=lambda b: -b[0])[:BEAM]
            last = ci
        beams = [(sc, p) for sc, _, p in states]
    sc, p = beams[0]
    return sc / len(p), p


def search(words: list[list[int]], ks: dict, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Search every form, stream and sign over the free base with the beam."""
    out = {}
    flat = np.array([r for w in words for r in w])[: PRE * 2]
    for form, (name, k), sign in itertools.product(FORMS, ks.items(), (1, -1)):
        at = entries(words, form=form)
        idx = np.array([a + j for w, a in zip(words, at, strict=True) for j in range(len(w))])[: PRE * 2]
        keyed = k[(np.arange(OFFSETS)[:, None] + idx) % len(k)]
        pre = model.score_batch((flat[None, :] - sign * keyed) % lp.N)
        best = (-99.0, "")
        for b in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(words, at=[int(b) + a for a in at], k=k, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"base {int(b)} :: {lp.latin(list(p)[:30])}")
        out[f"{form} {name}, sign {sign:+d}"] = best
    return out


def encipher(plain: list[list[int]], *, base: int, k: np.ndarray, form: tuple[str, str]) -> list[list[int]]:
    """Encipher words with each entering the stream at a base plus the previous word sum."""
    out: list[list[int]] = []
    total, prev, last = 0, 0, None
    for w in plain:
        j, word = base + (total if form[1] == "running" else prev), []
        for r in w:
            c = (r + int(k[j % len(k)])) % lp.N
            j += 1
            if c == last and avoid.RNG.random() < 0.81:
                c = (r + int(k[j % len(k)])) % lp.N
                j += 1
            word.append(c)
            last = c
        out.append(word)
        prev = int(sum(word) if form[0] == "index" else PV[word].sum())
        total += prev
    return out


def cut(words: list[list[int]]) -> list[list[int]]:
    """Return the words cut to the first HEAD runes."""
    out, left = [], d2.HEAD
    for w in words:
        out.append(w[:left])
        left -= len(out[-1])
        if not left:
            break
    return out


def _work(item: tuple) -> list[tuple]:
    i, words, null, ks = item
    real, nl = search(words, ks, d2.MODEL), search(null, ks, d2.MODEL)
    return [(real[k][0], nl[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted controls and the word-level CBC search on the heads and nulls."""
    ks = keys()
    rng = np.random.default_rng(433)
    segs = lp.segments()
    plain = lp.plain_segments()[3]
    print(f"python {sys.version.split()[0]}; forms {len(FORMS)}; streams {len(ks)}", flush=True)
    best = -99.0
    for form in FORMS:
        runs = []
        for _ in range(10):
            s, base = int(rng.integers(0, len(plain) - 70)), int(rng.integers(0, 4000))
            c = cut(encipher(plain[s:], base=base, k=ks["phi(p_n)"], form=form))
            runs.append(search(c, {"phi(p_n)": ks["phi(p_n)"]}, HELD)[f"{form} phi(p_n), sign +1"][0])
        best = max(best, *runs)
        print(f"controls {form}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = []
    for i, c, _ in d2.CIPHERS:
        words = cut(segs[i][0])
        lengths = np.cumsum([len(w) for w in words])[:-1]
        null = [x.tolist() for x in np.split(np.array(dshuffle(np.array(c), rng=rng)), lengths)]
        items.append((i, words, null, ks))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#433 word-level CBC ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
