"""Round #390: a filler after every occurrence of a trigger rune or pair: L' = L + the word's trigger count, solved and
held-prose bases against the unsolved word lengths; plants and unplanted texts are fitted against their own text.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.trigger_filler
"""

import itertools
import os
import sys

import numpy as np
from scipy.stats import chi2_contingency

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import CAP, counts, model, words

PLANTS, BASE, TARGET, MIN_SHARE, MAX_SHARE = 20, 506, 3316, 0.08, 0.12
CLASSES = [(i,) for i in range(lp.N)] + list(itertools.combinations(range(lp.N), 2))


def matrix(ws: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return the rune count matrix and the length of each word."""
    r = np.zeros((len(ws), lp.N), dtype=np.int64)
    for i, w in enumerate(ws):
        np.add.at(r[i], w, 1)
    return r, r.sum(axis=1)


def law(lengths: np.ndarray) -> np.ndarray:
    """Return the capped word-length counts."""
    return np.bincount(np.minimum(lengths, CAP), minlength=CAP + 1)[1:].astype(float)


def two_sample(a: np.ndarray | list[float], *, b: np.ndarray | list[float]) -> float:
    """Homogeneity p of two length histograms, so a small base's own noise counts; thin tail bins merged."""
    a, b = list(a), list(b)
    while len(a) > 2 and a[-1] + b[-1] < 10:
        a, b = [*a[:-2], a[-2] + a[-1]], [*b[:-2], b[-2] + b[-1]]
    keep = [i for i in range(len(a)) if a[i] + b[i] > 0]
    return float(chi2_contingency([[a[i] for i in keep], [b[i] for i in keep]], correction=False)[1])


def loglik(base: np.ndarray, *, c: np.ndarray) -> float:
    """Return the log-likelihood of counts under a smoothed base law."""
    return float(np.log((base + 0.5) / (base + 0.5).sum()) @ c)


def fits(ws: list[list[int]], target: list[int]) -> dict:
    """Return identity and binomial log-likelihoods, and each class's log-likelihood and fit p."""
    r, n = matrix(ws)
    c = counts(lengths=target)
    table = {}
    for t in CLASSES:
        p = law(n + r[:, list(t)].sum(axis=1))
        table[t] = (loglik(p, c=c), two_sample(p, b=c))
    return {"id": loglik(law(n), c=c), "bin": float((np.log(model(base=n.tolist())) @ c).max()), "t": table}


def supported(f: dict) -> list:
    """Return the triggers whose fit beats identity and binomial, best first."""
    return sorted(
        ((ll, p, t) for t, (ll, p) in f["t"].items() if ll > f["id"] and ll > f["bin"] and p >= 0.01), reverse=True
    )


def excluded(f: dict) -> bool:
    """Return whether every trigger fit is rejected."""
    return all(p < 0.01 for _, p in f["t"].values())


def main() -> None:
    """Fit trigger filler laws on the unsolved lengths with plants and unplanted controls."""
    rng = np.random.default_rng(390)
    paths = sorted((lp.RAW / "gutenberg").glob("pg*.txt"))
    plain = [w for s in lp.plain_segments() for w in s]
    share = np.bincount([x for w in plain for x in w], minlength=lp.N) / sum(map(len, plain))
    pool = [t for t in CLASSES if MIN_SHARE <= share[list(t)].sum() <= MAX_SHARE]
    prose = {p.stem: spell(p.read_text(encoding="utf-8", errors="ignore"), spelling="cw") for p in paths}
    prose = {k: v for k, v in prose.items() if len(v) >= 20_000}
    print(f"python {sys.version.split()[0]}; solved words {len(plain)}; classes {len(CLASSES)}; pool {len(pool)}")
    name = "pg1342"
    hits, found, ids = 0, 0, []
    for _ in range(PLANTS):
        t = pool[int(rng.integers(len(pool)))]
        at = int(rng.integers(0, len(prose[name]) - BASE - TARGET))
        base, tar = prose[name][at : at + BASE], prose[name][at + BASE : at + BASE + TARGET]
        r, n = matrix(tar)
        f = fits(base, (n + r[:, list(t)].sum(axis=1)).tolist())
        s = supported(f)
        hits += bool(s)
        found += any(x[2] == t for x in s)
        ids.append(round(f["t"][t][1], 3))
    print(f"controls plants: support {hits} of {PLANTS}; true class supported {found}; fit p {sorted(ids)}", flush=True)
    print(f"prose texts {len(prose)}", flush=True)
    for other in prose:
        at = len(prose[other]) // 3
        f = fits(prose[other][at : at + BASE], [len(w) for w in prose[other][at + BASE : at + BASE + TARGET]])
        print(f"   unplanted {other}: supported classes {len(supported(f))}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    real = words(segs=list(lp.UNSOLVED))
    for label, ws in (("solved", plain), (name, prose[name][:20_000])):
        f = fits(ws, real)
        best = sorted(((ll, p, t) for t, (ll, p) in f["t"].items()), reverse=True)[:3]
        top = max(f["t"].values(), key=lambda v: v[1])
        print(
            f"{label}: identity {f['id']:.1f}, binomial {f['bin']:.1f}; supported {len(supported(f))}; "
            f"excluded {excluded(f)}; best {[(round(a, 1), round(b, 4), c) for a, b, c in best]}; top p {top[1]:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
