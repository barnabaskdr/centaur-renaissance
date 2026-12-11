"""Roadmap #018.3, #018.4 and #018.6: whether the long-word lag-5 echo carries English's lag-5 differences or recurs at
lag 10, F's share after the preceding runes named on one half of the pages and tested on the other, and the prime
gate by the transcription's own punctuation.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.lag_five_echo
"""

import re
import sys

import numpy as np
from scipy.stats import binom

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.community_hypotheses import cheapest_untested_claims as t22
from liber_primus.statistics.community_hypotheses import marker_restarts_and_rules as v
from liber_primus.statistics.lag_and_period_scans import within_word_lag_matches as t27b
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3
from liber_primus.statistics.prime_numerology.prime_validator_power import share

N = lp.N
SHUFFLES = 1000


def lag_diffs(ws: list[list[int]], *, d: int) -> np.ndarray:
    """Return the lag-d rune differences mod N pooled over words longer than d."""
    return np.concatenate([(np.array(w[:-d]) - np.array(w[d:])) % N for w in ws if len(w) > d])


def w3(rng: np.random.Generator) -> None:
    """Compare the long-word lag-5 differences with English and with the lag-10 recurrence."""
    ws = [w for w in (x for s in t22.seg_words().values() for x in s) if len(w) >= 10]
    english = [w for t in k1.texts().values() for w in t if len(w) >= 10]
    q_e = np.bincount(lag_diffs(english, d=5), minlength=N) + 0.5
    flat = np.array([r for s in t22.seg_words().values() for w in s for r in w])
    q = np.bincount(flat, minlength=N) / len(flat)
    cuts = np.cumsum([len(w) for w in ws])[:-1]
    sims = [[list(x) for x in np.split(s, cuts)] for s in t27b.simulate(q=q, n=int(cuts[-1]) + len(ws[-1]), rng=rng)]
    q_c = np.bincount(np.concatenate([lag_diffs(s, d=5) for s in sims]), minlength=N) + 0.5
    llr = np.log(q_e / q_e.sum()) - np.log(q_c / q_c.sum())
    obs = float(llr[lag_diffs(ws, d=5)].sum())
    null = np.array([llr[lag_diffs(s, d=5)].sum() for s in sims])
    print(
        f"W3a long words ({len(ws)}, {len(lag_diffs(ws, d=5))} lag-5 pairs; English reference {len(english)} words): "
        f"log-likelihood ratio English against chain {obs:+.2f}, chains {null.mean():+.2f} (sd {null.std():.2f}); "
        f"upper p {(null >= obs).mean():.3f} (pass at < 0.025)"
    )
    w11 = [w for w in ws if len(w) >= 11]
    sims11 = [[w for w in s if len(w) >= 11] for s in sims]
    obs = t22.within_rate(w11, d=10)
    null = np.array([t22.within_rate(s, d=10) for s in sims11])
    print(
        f"W3b within-word lag-10 rate in {len(w11)} words of 11+ runes: {obs:.4f} against {null.mean():.4f} "
        f"(sd {null.std():.4f}); upper p {(null >= obs).mean():.3f} (pass at < 0.025)"
    )
    nz = llr.copy()
    nz[0] = 0.0  # zero differences are the known lag-5 excess; this reading asks whether the rest is English too
    obs = float(nz[lag_diffs(ws, d=5)].sum())
    null = np.array([nz[lag_diffs(s, d=5)].sum() for s in sims])
    print(
        f"   descriptive, non-zero differences only: {obs:+.2f} against {null.mean():+.2f}; upper p {(null >= obs).mean():.3f}"
    )


def f_after(c: np.ndarray, *, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-rune counts of F following that rune and the opportunities, skipping F after F."""
    prev, cur = c[:-1], c[1:] == lp.F
    ok = keep[1:] & keep[:-1] & (prev != lp.F)
    k = np.array([int((ok & (prev == r) & cur).sum()) for r in range(N)])
    n = np.array([int((ok & (prev == r)).sum()) for r in range(N)])
    return k, n


def w4(st: dict[str, np.ndarray]) -> None:
    """Name F-after-rune shares on one half of the pages and test them on the other."""
    c = st["runes"]
    for name, a, b in (("even → odd (test)", 0, 1), ("odd → even (reported)", 1, 0)):
        ka, na = f_after(c=c, keep=st["page"] % 2 == a)
        s = ka.sum() / na.sum()
        z = np.where(na > 0, (ka - na * s) / np.sqrt(np.maximum(na * s * (1 - s), 1e-9)), -99)
        named = [r for r in range(1, N) if z[r] > 2] or list(np.argsort(-z)[:2])
        kb, nb = f_after(c=c, keep=st["page"] % 2 == b)
        sb = kb.sum() / nb.sum()
        k, n = int(kb[named].sum()), int(nb[named].sum())
        p = float(binom.sf(k - 1, n, sb))
        print(
            f"W4 {name}: named {[lp.LATIN[r] for r in named]} (z {[round(float(z[r]), 1) for r in named]}); "
            f"held-out F share after them {k}/{n} = {k / n:.4f} against {sb:.4f}; one-sided p {p:.3f}"
        )


def units(split: str, segs: tuple[int, ...]) -> list[list[list[int]]]:
    """Return the words of each unit of the given segments, split at the given punctuation."""
    pg = t3.pages()
    out = []
    for s in segs:
        text = "".join(p for x, p in pg if x == s)
        for u in re.split(split, text):
            ws = [t3.runes(w) for w in re.split(r"[-&/%§'\s]+", u)]
            ws = [t3.plain(seg=s, r=w) if s in lp.SOLVED_PLAIN else w for w in ws if w]
            if ws:
                out.append(ws)
    return out


def w6(rng: np.random.Generator) -> None:
    """Test the prime gate by the transcription's own sentence and clause punctuation."""
    splits = {"sentences (.)": r"\.", 'clauses (. ; , : ")': r"[.;,:\"]"}
    rates = {}
    for name, sp in splits.items():
        us = units(split=sp, segs=lp.SOLVED_PLAIN)
        obs = share([sum(t3.gsum(w) for w in u) for u in us])
        words = [t3.gsum(w) for u in us for w in u]
        cuts = np.cumsum([len(u) for u in us])[:-1]
        null = np.array(
            [share([int(x.sum()) for x in np.split(rng.permutation(words), cuts)]) for _ in range(SHUFFLES)]
        )
        rates[name] = (obs, float(null.mean()))
        print(
            f"W6a solved {name} from the transcription ({len(us)}): prime share {obs:.3f} against word reshuffles "
            f"{null.mean():.3f}; p {(null >= obs).mean():.4f}"
        )
    for name, sp in splits.items():
        n = len(units(split=sp, segs=tuple(lp.UNSOLVED)))
        obs, chance = rates[name]
        p = binom.sf(int(np.ceil(obs * n)) - 1, n, chance)
        print(f"W6b unsolved {name}: {n} units; at the solved share {obs:.3f} a decryption reaches p {p:.2e}")


def main() -> None:
    """Run the lag-5 echo, F-share and prime-gate tests."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}")
    w3(rng)
    w4(v.stream())
    w6(rng)


if __name__ == "__main__":
    main()
