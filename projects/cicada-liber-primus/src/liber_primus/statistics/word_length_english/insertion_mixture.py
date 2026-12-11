"""Round #256: the unsolved word-length histogram as a mixture of a plaintext base and the base one rune longer, the
share q fitted by log-likelihood on the solved text and #239's texts, with bootstrap fit, per-segment homogeneity
and planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.insertion_mixture
"""

import re
import sys

import numpy as np
from scipy.stats import chi2

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.language_word_lengths.spelling_variant_likelihood import BINS, hist

QS = np.round(np.arange(0, 1.0001, 0.005), 3)
BOOT, MARGIN = 1000, float(np.log(100))


def mixture(base: np.ndarray, *, q: float) -> np.ndarray:
    """Return the mixture of a base law and the base one rune longer."""
    p = (base + 0.5) / (base + 0.5).sum()
    shifted = np.r_[0.0, p[:-1]]
    shifted[-1] += p[-1]
    return (1 - q) * p + q * shifted


def ll(h: np.ndarray, base: np.ndarray, q: float) -> float:
    """Return the log-likelihood of a length histogram under the mixture."""
    return float((h * np.log(mixture(base=base, q=q))).sum())


def fit(h: np.ndarray, base: np.ndarray) -> tuple[float, float]:
    """Return the best share q and its log-likelihood."""
    lls = [ll(h=h, base=base, q=float(q)) for q in QS]
    j = int(np.argmax(lls))
    return float(QS[j]), lls[j]


def deviance(h: np.ndarray, *, base: np.ndarray, q: float) -> float:
    """Return the deviance of the histogram from the fitted mixture."""
    m = h.sum() * mixture(base=base, q=q)
    nz = h > 0
    return float(2 * (h[nz] * np.log(h[nz] / m[nz])).sum())


def gof(h: np.ndarray, *, base: np.ndarray, rng: np.random.Generator) -> float:
    """Return the bootstrap goodness-of-fit p-value."""
    q, _ = fit(h=h, base=base)
    real = deviance(h=h, base=base, q=q)
    p = mixture(base=base, q=q)
    sims = []
    for _ in range(BOOT):
        s = rng.multinomial(h.sum(), p)
        sims.append(deviance(h=s, base=base, q=fit(h=s, base=base)[0]))
    return float((np.array(sims) >= real).mean())


def plant(words: list[int], n: int, q: float, rng: np.random.Generator) -> np.ndarray:
    """Return the histogram of lengths with a share q lengthened by one rune."""
    ls = rng.choice(words, size=n) + (rng.random(n) < q)
    return hist(lengths=ls.tolist())


def main() -> None:
    """Fit q on the unsolved histogram with solved, prose and planted controls."""
    rng = np.random.default_rng(256)
    ws = [w for t in k1.raw_texts().values() for w in re.findall(r"[A-Z]+", t.upper())]
    greedy = [len(runes(w)) for w in ws]
    bases = {
        "solved plaintext": hist(lengths=[len(w) for s in lp.plain_segments() for w in s]),
        "texts, greedy digraphs": hist(lengths=greedy),
        "texts, letter by letter": hist(lengths=[len(w) for w in ws]),
    }
    segs = {i: hist(lengths=[len(w) for w in lp.segments()[i][0]]) for i in lp.UNSOLVED}
    h = np.sum(list(segs.values()), axis=0)
    print(f"python {sys.version.split()[0]}; unsolved words {h.sum()}; bins {BINS}", flush=True)
    ok = 0
    for q in (0.35, 0.35, 0.35, 0.0):
        ph = plant(words=greedy, n=int(h.sum()), q=q, rng=rng)
        qf, _ = fit(h=ph, base=bases["texts, greedy digraphs"])
        p = gof(h=ph, base=bases["texts, greedy digraphs"], rng=rng)
        good = abs(qf - q) <= 0.05 and p >= 0.05 if q else qf <= 0.05
        ok += good
        print(f"   control q {q}: fitted {qf:.3f}, fit p {p:.3f}, passes {good}", flush=True)
    print(f"controls passing: {ok} of 4; gate {ok == 4}", flush=True)
    res = {}
    for name, base in bases.items():
        q, best = fit(h=h, base=base)
        res[name] = (q, best, ll(h=h, base=base, q=0.0), gof(h=h, base=base, rng=rng))
        print(f"   {name}: q {q:.3f}; log-likelihood {best:.1f} (q = 0: {res[name][2]:.1f}); fit p {res[name][3]:.3f}")
    lbl = res["texts, letter by letter"][2]
    for name in ("solved plaintext", "texts, greedy digraphs"):
        base = bases[name]
        q, best, ll0, p = res[name]
        per = [fit(h=s, base=base) for s in segs.values() if s.sum() >= 100]
        lr = 2 * (sum(b for _, b in per) - sum(ll(h=s, base=base, q=q) for s in segs.values() if s.sum() >= 100))
        hp = float(chi2.sf(lr, df=len(per) - 1))
        sup = p >= 0.05 and best - ll0 >= MARGIN and best - lbl >= MARGIN and hp >= 0.01
        print(
            f"#256 {name}: q {q:.3f}; per-segment q {[x for x, _ in per]}; homogeneity p {hp:.3f}; "
            f"lead over q = 0 {best - ll0:.1f}, over letter by letter {best - lbl:.1f}; supported {sup}"
        )


if __name__ == "__main__":
    main()
