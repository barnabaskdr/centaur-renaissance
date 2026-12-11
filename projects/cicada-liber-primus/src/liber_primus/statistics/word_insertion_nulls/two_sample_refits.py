"""Round #392: the insertion laws of #256, #270, #314, #320, #343 and #348 refitted on the solved base by a two-sample
chi-square, so the 506-word base's noise counts, with size and power from texts fitted against themselves.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.two_sample_refits
"""

import itertools
import os
import sys

import numpy as np
from scipy.stats import chi2

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import CAP, counts, words
from liber_primus.statistics.word_insertion_nulls.glued_short_words import glue
from liber_primus.statistics.word_shape_texts.latin_layer_shapes import compound, dist, nulls, perword
from liber_primus.statistics.word_shape_texts.latin_letter_layer import layer

GRID = np.round(np.arange(0, 0.6001, 0.01), 2)
MS = np.round(np.arange(0, 1.0001, 0.02), 2)
CHECKS, PLANTS, BASE, TARGET, REPS = range(5, 11), 20, 506, 2928, 20
TRUTH = {
    "binomial": 0.095,
    "one per word": 0.325,
    "compound": 0.07,
    "glue any": 0.1,
    "glue short": 0.3,
    "check rune": 8,
    "Latin layer": 0,
}


def homogeneity(base: np.ndarray, *, c: np.ndarray, params: int) -> tuple[float, float]:
    """Chi-square of the law scaled to the base's size against the target, as two samples; thin tail bins merged."""
    a, b = list(base * BASE), list(c.astype(float))
    while len(a) > 2 and a[-1] + b[-1] < 10:
        a, b = [*a[:-2], a[-2] + a[-1]], [*b[:-2], b[-2] + b[-1]]
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x + y > 0]
    na, nb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
    stat = sum((x - (x + y) * na / (na + nb)) ** 2 / ((x + y) * na / (na + nb)) for x, y in pairs)
    stat += sum((y - (x + y) * nb / (na + nb)) ** 2 / ((x + y) * nb / (na + nb)) for x, y in pairs)
    return float(stat), float(chi2.sf(stat, max(len(pairs) - 1 - params, 1)))


def glued(ls: np.ndarray, *, m: float, form: str, rng: np.random.Generator) -> np.ndarray:
    """Return the glued-length law averaged over repeated draws."""
    h = np.sum([counts(lengths=glue(lens=ls, m=float(m), form=form, rng=rng).tolist()) for _ in range(REPS)], axis=0)
    return h / h.sum()


def candidates(ws: list[list[int]], *, law: str, rng: np.random.Generator) -> list[tuple[float, np.ndarray]]:
    """Return the candidate laws of one insertion family over its grid."""
    ls = np.array([len(w) for w in ws])
    s = dist(lengths=ls.tolist())
    if law == "binomial":
        return [(g, nulls(s, g)) for g in GRID]
    if law == "one per word":
        return [(g, perword(s, g)) for g in GRID]
    if law == "compound":
        return [(g, compound(s, g)) for g in GRID]
    if law == "check rune":
        return [(m, dist(lengths=(ls + ls // m).tolist())) for m in CHECKS]
    if law.startswith("glue"):
        return [(m, glued(ls, m=m, form="any word" if law == "glue any" else "short words", rng=rng)) for m in MS]
    if law == "Latin layer":
        latin = [lp.latin(w) for w in ws]
        return [(0, np.mean([dist(lengths=layer(ws=latin, rng=rng)) for _ in range(REPS)], axis=0))]
    return [(0, s)]


def fit(ws: list[list[int]], c: np.ndarray, law: str, rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Return the maximum-likelihood parameter, chi-square, p and log-likelihood on the base's smoothed law."""
    rows = [(t, np.clip(p, 1e-6, None) / np.clip(p, 1e-6, None).sum()) for t, p in candidates(ws, law=law, rng=rng)]
    t, p = max(rows, key=lambda r: float(np.log(r[1]) @ c))
    return (t, *homogeneity(p, c=c, params=1 if len(rows) > 1 else 0), float(np.log(p) @ c))


def plant(ws: list[list[int]], law: str, t: float, rng: np.random.Generator) -> list[int]:
    """Return word lengths with an insertion planted at rate t."""
    ls = np.array([len(w) for w in ws])
    if law == "binomial":
        return (ls + rng.binomial(ls, t)).tolist()
    if law == "one per word":
        return (ls + (rng.random(len(ls)) < t)).tolist()
    if law == "compound":
        return (ls + (rng.random(len(ls)) < t) * rng.choice(ls, len(ls))).tolist()
    if law == "check rune":
        return (ls + ls // int(t)).tolist()
    if law == "Latin layer":
        return layer(ws=[lp.latin(w) for w in ws], rng=rng)
    return glue(lens=ls, m=t, form="any word" if law == "glue any" else "short words", rng=rng).tolist()


def main() -> None:
    """Refit the insertion laws by two-sample chi-square with size and power texts."""
    rng = np.random.default_rng(392)
    paths = sorted((lp.RAW / "gutenberg").glob("pg*.txt"))
    prose = {p.stem: spell(p.read_text(encoding="utf-8", errors="ignore"), spelling="cw") for p in paths}
    prose = {k: v for k, v in prose.items() if len(v) >= 20_000}
    names = sorted(prose)
    print(f"python {sys.version.split()[0]}; prose {len(names)}; laws {len(TRUTH)}", flush=True)
    for law, t in TRUTH.items():
        size, power = [], []
        for n in range(PLANTS):
            ws = prose[names[n % len(names)]]
            at = int(rng.integers(0, len(ws) - BASE - TARGET))
            base, tar = ws[at : at + BASE], ws[at + BASE : at + BASE + TARGET]
            c = counts(lengths=plant(tar, law, t, rng))
            size.append(fit(base, c, law, rng)[2])
            power.append(fit(base, c, "identity", rng)[2])
        print(
            f"{law}: size {sum(p >= 0.01 for p in size)} of {PLANTS}; "
            f"identity rejected {sum(p < 0.01 for p in power)} of {PLANTS}",
            flush=True,
        )
    rows = {law: [] for law in ("identity", *TRUTH)}
    for a, b in itertools.pairwise(names):
        base, tar = prose[a][1000 : 1000 + BASE], prose[b][1000 : 1000 + TARGET]
        for law in rows:
            rows[law].append(fit(base, counts(lengths=[len(w) for w in tar]), law, rng)[2] >= 0.01)
    print(
        f"different books, pairs {len(names) - 1}: " + "; ".join(f"{k} {sum(v)}" for k, v in rows.items()), flush=True
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    plain = [list(w) for ws in lp.plain_segments() for w in ws if w]
    c = counts(lengths=words(segs=list(lp.UNSOLVED)))
    for law in ("identity", *TRUTH):
        t, st, p, ll = fit(plain, c, law, rng)
        print(f"   {law}: parameter {t}, chi {st:.1f}, p {p:.4g}, loglik {ll:.1f}", flush=True)
    print(f"solved words {len(plain)}; mean solved {np.mean([len(w) for w in plain]):.3f}; capped at {CAP}")


if __name__ == "__main__":
    main()
