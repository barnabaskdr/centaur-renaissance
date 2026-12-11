"""Round #343: unsolved word lengths against the solved words through a Latin-letter layer, binomial nulls, one null
per word and a compound mixture, each fitted on the solved base, by χ² and p, with power and specificity plants.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.latin_layer_shapes
"""

import sys

import numpy as np
from scipy.stats import binom, chi2

from liber_primus.core import gematria as lp
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import CAP, counts, words
from liber_primus.statistics.word_shape_texts.latin_letter_layer import layer

GRID = np.round(np.arange(0, 0.6001, 0.005), 3)


def dist(lengths: list[int]) -> np.ndarray:
    """Return the word-length law of a length list."""
    return counts(lengths=lengths) / len(lengths)


def nulls(s: np.ndarray, q: float) -> np.ndarray:
    """Return the binomial-null law of a base at rate q."""
    out = np.zeros(CAP)
    for n, w in enumerate(s, start=1):
        m = np.arange(n, 2 * n + 1)
        np.add.at(out, np.minimum(m, CAP) - 1, w * binom.pmf(m - n, n, q))
    return out


def perword(s: np.ndarray, r: float) -> np.ndarray:
    """Return the one-null-per-word law of a base at rate r."""
    out = (1 - r) * s
    out[1:] += r * s[:-1]
    out[-1] += r * s[-1]
    return out


def compound(s: np.ndarray, a: float) -> np.ndarray:
    """Return the compound-word mixture law of a base at rate a."""
    two = np.convolve(s, s)
    two = np.r_[0, two[: CAP - 1]]
    two[-1] += 1 - two.sum()
    return (1 - a) * s + a * two


def chi(c: np.ndarray, p: np.ndarray, params: int) -> tuple[float, float]:
    """Return the chi-square and p-value of counts against a law."""
    p = np.clip(p, 1e-12, None)
    e, o = list(p / p.sum() * c.sum()), list(c.astype(float))
    while len(e) > 2 and e[-1] < 5:
        e, o = [*e[:-2], e[-2] + e[-1]], [*o[:-2], o[-2] + o[-1]]
    stat = float(sum((a - b) ** 2 / b for a, b in zip(o, e, strict=True)))
    return stat, float(chi2.sf(stat, len(e) - 1 - params))


def models(c: np.ndarray, s: np.ndarray, lat: np.ndarray) -> dict[str, tuple[float, float, str]]:
    """Return the fit of each insertion model to the counts."""
    out = {"S": (*chi(c=c, p=s, params=0), ""), "Latin layer": (*chi(c=c, p=lat, params=0), "")}
    for name, f in (("binomial nulls", nulls), ("one null per word", perword), ("compound", compound)):
        ll = [np.log(np.clip(f(s, g), 1e-12, None)) @ c for g in GRID]
        g = float(GRID[int(np.argmax(ll))])
        out[name] = (*chi(c=c, p=f(s, g), params=1), f"{g:.3f}")
    return out


def favoured(m: dict[str, tuple[float, float, str]]) -> bool:
    """Return whether the Latin layer is the best fit and passes."""
    best = min(m, key=lambda k: m[k][0])
    return best == "Latin layer" and m[best][1] >= 0.01


def main() -> None:
    """Fit the Latin layer and null models with power and specificity plants."""
    rng = np.random.default_rng(343)
    plain = [list(w) for ws in lp.plain_segments() for w in ws if w]
    s = dist(lengths=[len(w) for w in plain])
    latin = [lp.latin(w) for w in plain]
    lat = np.mean([dist(lengths=layer(ws=latin, rng=rng)) for _ in range(50)], axis=0)
    pl = counts(lengths=(rng.choice(CAP, 3000, p=lat / lat.sum()) + 1).tolist())
    pb = counts(lengths=(rng.choice(CAP, 3000, p=nulls(s, 0.095) / nulls(s, 0.095).sum()) + 1).tolist())
    gate = favoured(m=models(c=pl, s=s, lat=lat)) and not favoured(m=models(c=pb, s=s, lat=lat))
    c = counts(lengths=words(segs=list(lp.UNSOLVED)))
    m = models(c=c, s=s, lat=lat)
    print(f"python {sys.version.split()[0]}; solved words {len(plain)}; unsolved words {int(c.sum())}; plants {gate}")
    for name, (st, p, g) in m.items():
        print(f"   {name}{' ' + g if g else ''}: chi {st:.1f}, p {p:.4g}")
    best = min(m, key=lambda k: m[k][0])
    print(
        f"#343 best {best}; Latin favoured {gate and favoured(m=m)}; any p >= 0.01 {any(v[1] >= 0.01 for v in m.values())}"
    )


if __name__ == "__main__":
    main()
