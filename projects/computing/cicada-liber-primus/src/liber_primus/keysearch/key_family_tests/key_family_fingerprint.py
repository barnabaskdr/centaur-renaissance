"""Roadmap #144: which key families the unsolved pages' fingerprint admits. 200 English windows, each with its own word
starts, are enciphered as c = p + k + per-word shift under the skip rule, with q fitted so the median doublet share
is the observed one; a family is admitted when all ten statistics fall inside its simulated 2.5-97.5% range.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.key_family_tests.key_family_fingerprint
"""

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

TEXTS = ("Emerson, Self-Reliance", "Crowley, Liber AL", "Hofstadter, Gödel, Escher, Bach")
NAMED = ("primes", "phi(primes)", "squares", "prime gaps")
BYTES = ("2012/cicada.jpg reject", "2014/liber-primus-complete/00.jpg reject", "2013/gematria-primus.jpg mod")
WORDS = ("doublet rate inside words", "doublet rate across words")
# a diagnostic, not the committed setting: F is enciphered like any rune
CLEAR_F = os.environ.get("NOF") != "1"


@njit(cache=False)
def _encipher(p, starts, k, offs, shift, soffs, q, seed, clear_f, sgn):
    np.random.seed(seed)
    c = np.empty_like(p)
    for r in range(p.shape[0]):
        j, w = offs[r], soffs[r] - 1
        for t in range(p.shape[1]):
            if starts[r, t]:
                w += 1
            if clear_f and p[r, t] == 0:
                c[r, t] = 0
                continue
            x = (p[r, t] + sgn[r, t] * k[j] + shift[w]) % 29
            while t > 0 and x == c[r, t - 1] and np.random.random() < q:
                j += 1
                x = (p[r, t] + sgn[r, t] * k[j] + shift[w]) % 29
            c[r, t] = x
            j += 1
    return c


def _english() -> list[list[int]]:
    text = e1.BOOK.read_text(encoding="utf-8")
    body = text[text.index("*** START") : text.index("*** END")].upper()
    return [runes(w) for w in re.findall(r"[A-Z]+", body[body.index("\n") :])]


LANGUAGES = {"english": _english, "latin": e6.latin_text, "old english": e6.old_english}


def windows(
    lengths: list[int], count: int, rng: np.random.Generator, language: str
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return windows of the language's plaintext (#006.1's for English) with their own word starts, per segment."""
    words = LANGUAGES[language]()
    stream = np.array([r for w in words for r in w], dtype=np.int64)
    start = np.zeros(len(stream), dtype=bool)
    start[np.cumsum([0] + [len(w) for w in words[:-1]])] = True
    offs = rng.integers(0, len(stream) - sum(lengths), size=count)
    segs, sts, at = [], [], 0
    for n in lengths:
        idx = offs[:, None] + at + np.arange(n)[None, :]
        segs.append(stream[idx])
        sts.append(start[idx])
        at += n
    return segs, sts


@cache
def _keys() -> dict[str, np.ndarray]:
    held = {**r77.tiers()[0], **r77.tiers()[1]}
    out = {f"{t} :: {x}": v for t in TEXTS for x, v in k1.transforms(ws=held[t]).items()}
    named = r95.streams()
    out |= {f"named {n}": named[n] for n in NAMED}
    art = ws.streams(family="text", texts="artefacts")
    out |= {f"bytes {n}": art[n] for n in BYTES}
    out["uniform random"] = np.random.default_rng(144).integers(lp.N, size=400_000)
    return {n: np.asarray(v, dtype=np.int64) for n, v in out.items()}


def signs(p: np.ndarray, st: np.ndarray, rule: str, rng: np.random.Generator) -> np.ndarray:
    """Return #149's per-word sign (+1 or -1) at each rune, constant over a plaintext word; no rule gives +1."""
    if not rule:
        return np.ones_like(p)
    st = st.copy()
    st[:, 0] = True
    wid = np.cumsum(st, axis=1) - 1
    first = np.take_along_axis(p, np.maximum.accumulate(np.where(st, np.arange(p.shape[1]), 0), axis=1), axis=1)
    if rule == "index parity":
        minus = first % 2 == 1
    elif rule == "prime mod 4":
        minus = e1.PRIMES[first] % 4 == 3
    elif rule == "GP sum parity":
        pr = e1.PRIMES[p]
        tot = np.zeros(wid.shape, dtype=np.int64)
        for r in range(p.shape[0]):
            tot[r] = np.bincount(wid[r], weights=pr[r]).astype(np.int64)[wid[r]]
        minus = tot % 2 == 1
    else:
        minus = rng.integers(0, 2, size=(p.shape[0], wid.max() + 1)).astype(bool)[np.arange(p.shape[0])[:, None], wid]
    return np.where(minus, -1, 1).astype(np.int64)


def _cipher(plain, *, sts, k, shift, q, seed, clear_f, sgns):
    rng = np.random.default_rng(seed)
    out = []
    for p, st, sgn in zip(plain, sts, sgns, strict=True):
        n = p.shape[1]
        # a stream shorter than four segment lengths cycles, as a short key would
        k = k if len(k) >= 4 * n else np.resize(k, 4 * n)
        offs = rng.integers(0, len(k) - 3 * n, size=len(p))
        soffs = rng.integers(0, len(shift) - n, size=len(p))
        out.append(
            _encipher(p, starts=st, k=k, offs=offs, shift=shift, soffs=soffs, q=q, seed=seed, clear_f=clear_f, sgn=sgn)
        )
    return out


def _share(c: list[np.ndarray]) -> float:
    return float(np.median(np.concatenate([s[:, 1:] == s[:, :-1] for s in c], axis=1).mean(axis=1)))


def family(
    job: tuple[str, bool, bool, int, int, float, str, str, str],
) -> tuple[str, bool, float, dict, list[str], dict]:
    """Fit q for one family, then return its fingerprint ranges at the given tail and the statistics it fails."""
    name, shifted, clear_f, count, seed, tail, layer, language, sign = job
    k = _keys()[name]
    if layer:
        # #142's solved-key layer, advancing with the key, skips included
        lay = e1.key_array(name=layer, n=len(layer))
        k = k + lay[np.arange(len(k)) % len(lay)]
    segs = lp.segments()
    obs_c = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    obs_st = [np.concatenate([[True] + [False] * (len(w) - 1) for w in segs[i][0]]).astype(bool) for i in lp.UNSOLVED]
    obs = {s: float(v[0]) for s, v in e1.fingerprint(c=[x[None, :] for x in obs_c], starts=obs_st).items()}
    plain, sts = windows(
        lengths=[len(s) for s in obs_c], count=count, rng=np.random.default_rng(3301 + seed), language=language
    )
    sgns = [
        signs(p=p, st=st, rule=sign, rng=np.random.default_rng(149 + seed)) for p, st in zip(plain, sts, strict=True)
    ]
    shift = np.asarray(r95.streams()["primes"], dtype=np.int64) if shifted else np.zeros(15_001, dtype=np.int64)
    lo, hi = 0.0, 1.0
    if (
        _share(_cipher(plain=plain, sts=sts, k=k, shift=shift, q=1.0, seed=1 + 10 * seed, clear_f=clear_f, sgns=sgns))
        > obs["doublet share"]
    ):
        lo = 1.0
    else:
        for _ in range(14):
            mid = (lo + hi) / 2
            if (
                _share(
                    _cipher(
                        plain=plain, sts=sts, k=k, shift=shift, q=mid, seed=1 + 10 * seed, clear_f=clear_f, sgns=sgns
                    )
                )
                > obs["doublet share"]
            ):
                lo = mid
            else:
                hi = mid
    q = (lo + hi) / 2 if lo < 1.0 else 1.0
    c = _cipher(plain=plain, sts=sts, k=k, shift=shift, q=q, seed=2 + 10 * seed, clear_f=clear_f, sgns=sgns)
    fp = e1.fingerprint(c=c, starts=[s[0] for s in sts])
    # e1 marks word starts from the first window only; recompute the two word statistics from each window's own
    pairs = np.concatenate([s[:, 1:] == s[:, :-1] for s in c], axis=1)
    inside = np.concatenate([~st[:, 1:] for st in sts], axis=1)
    fp[WORDS[0]] = (pairs & inside).sum(axis=1) / inside.sum(axis=1)
    fp[WORDS[1]] = (pairs & ~inside).sum(axis=1) / (~inside).sum(axis=1)
    ranges = {s: tuple(np.percentile(v, [tail, 100 - tail])) for s, v in fp.items() if s != "pairs"}
    bad = [s for s, (a, b) in ranges.items() if not a <= obs[s] <= b]
    return name, shifted, q, ranges, bad, obs


def main() -> None:
    """Run the fingerprint test for every key family and print which are admitted."""
    names = list(_keys())
    print(f"key lengths { ({n: len(v) for n, v in _keys().items()}) }", flush=True)
    print(f"python {sys.version.split()[0]}; families {2 * len(names)}; windows {e1.TEXTS}", flush=True)
    jobs = [(n, s, CLEAR_F, e1.TEXTS, 0, 2.5, "", "english", "") for n in names for s in (False, True)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(family, jobs))
    print(f"F in clear {CLEAR_F}; observed { ({s: round(v, 4) for s, v in res[0][5].items()}) }")
    admitted = []
    for name, shifted, q, ranges, bad, _ in res:
        tag = f"{name}{' + word shift' if shifted else ''}"
        big = ranges["bigram IoC"]
        col = ranges["column IoC max |ratio - 1|"]
        print(f"   {tag:62s} q {q:.3f} bigram {big[0]:.3f}-{big[1]:.3f} column {col[0]:.4f}-{col[1]:.4f} fails {bad}")
        admitted += [] if bad else [tag]
    print(f"admitted {len(admitted)} of {len(res)}: {admitted}")


if __name__ == "__main__":
    main()
