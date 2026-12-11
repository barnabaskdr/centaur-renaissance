"""Roadmap #021.8b, #021.9, #021.11a and #021.14 on the unsolved pages: word-first and word-last runes as a null
cipher, Bacon's biliteral cipher in three two-way layout choices, the Rök stone's coordinate runes read as a
fractionation, and 3301's large numbers read as Gödel numbers.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.null_and_biliteral_streams
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.community_hypotheses import cheapest_untested_claims as t22
from liber_primus.statistics.lag_and_period_scans import within_word_lag_matches as t27b
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

N = lp.N
SHUFFLES = 1000
WINDOW = 20
BACON = "ABCDEFGHIKLMNOPQRSTUWXYZ"  # Bacon's 24 letters: I/J and U/V share a group
GRIDS = (8, 5)  # the Elder Futhark's aettir of eight, and a 6 x 5 grid
NUMBERS = sorted({x for x in k1.SEED_INTS if x >= 100} | {167, 761, 1033, 845145127, 1231507051321})


def ioc(x: np.ndarray, k: int) -> float:
    """Return the index of coincidence of x over k symbols."""
    c = np.bincount(x, minlength=k)
    return float((c * (c - 1)).sum() / max(len(x) * (len(x) - 1), 1) * k)


def chains(ws: list[list[int]], *, rng: np.random.Generator) -> list[list[list[int]]]:
    """Return simulated rune chains split at the real word boundaries, from the pooled shares."""
    flat = np.array([r for w in ws for r in w])
    q = np.bincount(flat, minlength=N) / len(flat)
    cuts = np.cumsum([len(w) for w in ws])[:-1]
    return [[list(x) for x in np.split(s, cuts)] for s in t27b.simulate(q=q, n=len(flat), rng=rng)]


def z8b(rng: np.random.Generator) -> None:
    """Test word-initial and word-final runes as a null cipher by IoC against simulated chains."""
    ws = [w for s in t22.seg_words().values() for w in s]
    sims = chains(ws=ws, rng=rng)
    for name, pick in (("initial", 0), ("final", -1)):
        obs = ioc(np.array([w[pick] for w in ws]), N)
        null = np.array([ioc(np.array([w[pick] for w in s]), N) for s in sims])
        print(
            f"Z8b word-{name} runes ({len(ws)} words): IoC {obs:.4f} against chains {null.mean():.4f} "
            f"(sd {null.std():.4f}); upper p {(null >= obs).mean():.3f} (pass at < 0.025)"
        )


def layout_streams() -> dict[str, np.ndarray]:
    """Return the three two-way choices: a word holds F, a word ends at a dot not a dash, a line ends inside a word."""
    text = "".join(p for s, p in t3.pages() if s in lp.UNSOLVED)
    toks = re.findall(rf"([{lp.RUNES}]+)([^{lp.RUNES}]?)", text)
    lines = [ln.strip() for ln in text.split("/") if any(c in lp.IDX for c in ln)]
    return {
        "word holds F": np.array([lp.RUNES[lp.F] in w for w, _ in toks], int),
        "word ends at a dot": np.array([sep == "." for _, sep in toks if sep in ".-"], int),
        "line ends inside a word": np.array([ln[-1] in lp.IDX for ln in lines[:-1]], int),
    }


def best_window(bits: np.ndarray, *, as_runes: bool) -> float:
    """Return the best 5-bit window score of a bit stream over offsets and bit flips."""
    best = -99.0
    for off in range(5):
        for flip in (0, 1):
            b = bits[off:] ^ flip
            v = b[: len(b) // 5 * 5].reshape(-1, 5) @ (1 << np.arange(4, -1, -1))
            if as_runes:
                r = v[v < N]
            else:
                r = np.array([x for ws in words("".join(BACON[x] for x in v if x < len(BACON))) for x in ws])
            if len(r) >= WINDOW:
                win = np.lib.stride_tricks.sliding_window_view(r, WINDOW)
                best = max(best, float(d2.MODEL.score_batch(win).max()))
    return best


def z9(rng: np.random.Generator) -> None:
    """Score each two-way layout of Bacon biliteral reading against permutation nulls."""
    for name, bits in layout_streams().items():
        for as_runes in (False, True):
            obs = best_window(bits=bits, as_runes=as_runes)
            null = np.array([best_window(bits=rng.permutation(bits), as_runes=as_runes) for _ in range(SHUFFLES)])
            print(
                f"Z9 {name} ({len(bits)} bits, share {bits.mean():.3f}) as {'runes' if as_runes else 'Bacon letters'}: "
                f"best {WINDOW}-rune window {obs:.3f}, shuffles max {null.max():.3f}, upper p {(null >= obs).mean():.3f}; "
                f"pass {obs >= k1.HIT and obs > null.max()}"
            )


def z11a(rng: np.random.Generator) -> None:
    """Test the Rök coordinate-rune fractionation on each grid size against simulated chains."""
    streams = [t22.seg_stream(ws) for ws in t22.seg_words().values()]
    sims = [chains(ws=[list(s)], rng=rng) for s in streams]
    for g in GRIDS:
        k = (N + g - 1) // g * g

        def stat(ss: list[np.ndarray], g: int = g, k: int = k) -> float:
            return ioc(np.concatenate([(s[:-1] % g) * k + s[1:] // g for s in ss]), g * k)

        obs = stat(streams)
        null = np.array([stat([np.array(x[t][0]) for x in sims]) for t in range(t27b.SIMS)])
        print(
            f"Z11a grid of {g}: re-paired coordinates (position, next row) IoC {obs:.4f} against chains "
            f"{null.mean():.4f} (sd {null.std():.4f}); upper p {(null >= obs).mean():.3f} (pass at < 0.005)"
        )


def factor(n: int) -> dict[int, int]:
    """Return the prime factorisation of n as a prime-to-exponent dict."""
    out, p = {}, 2
    while p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def z14() -> None:
    """Print the Gödel reading of each large number as prime exponents."""
    primes = lp.primes(200)
    print(f"Z14 Gödel readings of {len(NUMBERS)} numbers: exponents over 2, 3, 5, … as runes")
    for n in NUMBERS:
        f = factor(n)
        top = max(f)
        if top not in primes:
            print(f"   {n}: largest prime factor {top} lies beyond the 200th prime, so no Gödel string")
            continue
        ex = [f.get(p, 0) % N for p in primes[: primes.index(top) + 1]]
        print(f"   {n} = {' · '.join(f'{p}^{e}' for p, e in f.items())}: {lp.latin(ex)[:60]}")


def main() -> None:
    """Run the null-cipher, biliteral, Rök and Gödel tests."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}; chains {t27b.SIMS}")
    z8b(rng)
    z9(rng)
    z11a(rng)
    z14()


if __name__ == "__main__":
    main()
