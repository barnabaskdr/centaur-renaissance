"""Round #270: the unsolved word lengths fitted as a plaintext word sequence with short words (or any word) glued to
the next at rate m, on the solved text and greedy-spelt texts, with bootstrap fit and planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.glued_short_words
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.language_word_lengths.spelling_variant_likelihood import hist

MS = np.round(np.arange(0, 1.0001, 0.02), 2)
REPS, BOOT, MARGIN = 20, 1000, float(np.log(100))
FORMS = ("short words", "any word")


def glue(lens: np.ndarray, *, m: float, form: str, rng: np.random.Generator) -> np.ndarray:
    """Return word lengths with words glued to the next at rate m."""
    flag = rng.random(len(lens)) < m
    if form == "short words":
        flag &= lens <= 2
    starts = np.flatnonzero(np.r_[True, ~flag[:-1]])
    return np.add.reduceat(lens, starts)


def table(lens: np.ndarray, form: str, rng: np.random.Generator) -> np.ndarray:
    """Return the log-probability table of glued lengths for each m."""
    rows = []
    for m in MS:
        h = np.sum(
            [hist(lengths=glue(lens=lens, m=float(m), form=form, rng=rng).tolist()) for _ in range(REPS)], axis=0
        )
        rows.append((h + 0.5) / (h + 0.5).sum())
    return np.log(np.array(rows))


def fit(h: np.ndarray, lp_: np.ndarray) -> tuple[int, float]:
    """Return the best m index and its log-likelihood."""
    lls = lp_ @ h
    j = int(np.argmax(lls))
    return j, float(lls[j])


def deviance(h: np.ndarray, *, lp_: np.ndarray, j: int) -> float:
    """Return the deviance of the counts from the fitted law."""
    m = h.sum() * np.exp(lp_[j])
    nz = h > 0
    return float(2 * (h[nz] * np.log(h[nz] / m[nz])).sum())


def gof(h: np.ndarray, *, lp_: np.ndarray, rng: np.random.Generator) -> float:
    """Return the bootstrap goodness-of-fit p-value."""
    j, _ = fit(h=h, lp_=lp_)
    real = deviance(h=h, lp_=lp_, j=j)
    sims = []
    for _ in range(BOOT):
        s = rng.multinomial(h.sum(), np.exp(lp_[j]))
        sims.append(deviance(h=s, lp_=lp_, j=fit(h=s, lp_=lp_)[0]))
    return float((np.array(sims) >= real).mean())


def main() -> None:
    """Fit glue rates on the unsolved lengths with solved, greedy-spelt and planted controls."""
    rng = np.random.default_rng(270)
    ws = [w for t in k1.raw_texts().values() for w in re.findall(r"[A-Z]+", t.upper())]
    bases = {
        "solved plaintext": np.array([len(w) for s in lp.plain_segments() for w in s]),
        "texts, greedy digraphs": np.array([len(runes(w)) for w in ws]),
    }
    h = hist(lengths=[len(w) for i in lp.UNSOLVED for w in lp.segments()[i][0]])
    n = int(h.sum())
    print(f"python {sys.version.split()[0]}; unsolved words {n}; base words {[len(b) for b in bases.values()]}")
    tabs = {(b, f): table(lens=v, form=f, rng=rng) for b, v in bases.items() for f in FORMS}
    g = bases["texts, greedy digraphs"]
    ok = 0
    for m in (0.5, 0.5, 0.0):
        a = int(rng.integers(0, len(g) - 3 * n))
        ph = hist(lengths=list(glue(lens=g[a : a + 3 * n], m=m, form="short words", rng=rng)[:n]))
        lp_ = tabs[("texts, greedy digraphs", "short words")]
        mf = float(MS[fit(h=ph, lp_=lp_)[0]])
        p = gof(h=ph, lp_=lp_, rng=rng)
        good = abs(mf - m) <= 0.1 and p >= 0.05 if m else mf <= 0.1
        ok += good
        print(f"   control m {m}: fitted {mf:.2f}, fit p {p:.3f}, passes {good}", flush=True)
    print(f"controls passing: {ok} of 3; gate {ok == 3}", flush=True)
    for f in FORMS:
        sup = []
        for b in bases:
            lp_ = tabs[(b, f)]
            j, best = fit(h=h, lp_=lp_)
            p = gof(h=h, lp_=lp_, rng=rng)
            lead = best - float(lp_[0] @ h)
            sup.append(p >= 0.05 and lead >= MARGIN)
            print(f"#270 {f}, {b}: m {MS[j]:.2f}; fit p {p:.3f}; lead over m = 0 {lead:.1f}; passes {sup[-1]}")
        print(f"#270 {f}: supported {all(sup)}")


if __name__ == "__main__":
    main()
