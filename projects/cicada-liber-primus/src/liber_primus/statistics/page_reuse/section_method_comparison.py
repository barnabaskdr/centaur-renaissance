"""Round #517 part A: does the method change between ciphers that all read flat? Compares neighbouring sections' lag
1-3 difference tables, word-place runes and doublets at #516's boundaries against random boundaries. Stages:
controls, plants, real; real needs docs/rounds/517.md committed and clean.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.section_method_comparison
"""

import os

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, REPS, ALPHA, GROUPS = lp.N, 20000, 0.005, 2
FAMILIES = ("lag 1", "lag 2", "lag 3", "word place", "doublets")
FLAT = ("totient", "running", "autokey skip", "skip 0.4", "no skip")
PLANTS = 10


def rules_clean() -> None:
    """Check that the 517 rules are committed and clean."""
    b.rules_clean("517")


def features(c: np.ndarray, *, lay: s1.Layout) -> np.ndarray:
    """Return one count table per page: pages by family by cell, 116 cells, lag rows padded with zeros."""
    pages = np.unique(lay.page)
    out = np.zeros((len(pages), len(FAMILIES), 4 * N), np.int32)
    place = np.minimum(3, 2 * lay.word_end + (~lay.word_start & ~lay.word_end))
    for i, g in enumerate(pages):
        idx = np.flatnonzero(lay.page == g)
        q = c[idx]
        for k in (1, 2, 3):
            out[i, k - 1, :N] = np.bincount((q[k:] - q[:-k]) % N, minlength=N)
        out[i, 3] = np.bincount(place[idx] * N + q, minlength=4 * N)
        out[i, 4, :2] = (q[1:] == q[:-1]).sum(), (q[1:] != q[:-1]).sum()
    return out


def chi(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Chi-square over degrees of freedom between two tables, per family, on cells seen in either."""
    both = a + c
    na, nc = a.sum(axis=-1, keepdims=True), c.sum(axis=-1, keepdims=True)
    e = both * na / np.maximum(1, na + nc)
    v = both * na * nc / np.maximum(1, (na + nc) ** 2)
    s = (a - e) ** 2 / np.maximum(1e-9, v)
    return s.sum(axis=-1) / np.maximum(1, (both > 0).sum(axis=-1) - 1)


def partition(table: np.ndarray, *, at: np.ndarray) -> np.ndarray:
    """Mean neighbour distance over the sections that boundaries cut, per family."""
    s = np.add.reduceat(table, np.r_[0, np.sort(at)], axis=0)
    return chi(s[:-1], s[1:]).mean(axis=0)


def test(table: np.ndarray, sets: dict[str, np.ndarray], rng: np.random.Generator, reps: int) -> dict:
    """Return the real partition values and the random-boundary nulls with one maximum per replicate."""
    n = len(table)
    real = np.array([partition(table, at=at) for at in sets.values()])
    null = np.zeros((reps, *real.shape))
    for r in range(reps):
        for j, at in enumerate(sets.values()):
            null[r, j] = partition(table, at=rng.permutation(np.arange(1, n))[: len(at)])
    mu, sd = null.mean(axis=0), null.std(axis=0)
    z, top = (real - mu) / sd, ((null - mu) / sd).max(axis=(1, 2))
    return {
        "z": {k: dict(zip(FAMILIES, v.round(2).tolist(), strict=True)) for k, v in zip(sets, z, strict=True)},
        "max": float(z.max()),
        "bar": float(np.quantile(top, 1 - ALPHA / GROUPS)),
    }


def stream(kind: str, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Encipher one section; every kind reads flat, and the plaintext autokey keeps the skip rule."""
    n = len(p)
    rate = {"skip 0.4": 0.4, "no skip": 0.0}.get(kind, 0.81)
    if kind == "running":
        at = int(rng.integers(len(WORDS) - 4 * n))
        key = WORDS[at : at + 3 * n].tolist()
    else:
        key = avoid.keys("totient primes" if kind == "totient" else "uniform random", 3 * n)
    plain = (p + np.r_[rng.integers(N), p[:-1]]) % N if kind == "autokey skip" else p
    return np.array(avoid.encipher(plain.tolist(), key=key, rule="skip key", rate=rate))[:n]


WORDS = np.concatenate([np.array(w) for w in english()])


def plant(
    first: str, second: str, lay: s1.Layout, rng: np.random.Generator, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate two flat ciphers over random sections of whole pages, on one English text in LP2's page sizes."""
    pages = np.unique(lay.page)
    plain = WORDS[: len(lay.page)]
    cuts = np.sort(rng.permutation(np.arange(1, len(pages)))[:count])
    out = plain.copy()
    edge = np.r_[0, cuts, len(pages)]
    for s in range(len(edge) - 1):
        mask = np.isin(lay.page, pages[edge[s] : edge[s + 1]])
        out[mask] = stream(second if s % 2 else first, plain[mask], rng)
    return out, cuts


def real_sets(lay: s1.Layout) -> dict[str, np.ndarray]:
    """Return the real boundary sets of the unsolved pages."""
    rows = [r for r in b.join(False) if r["solved"] == "0"]
    sets = b.sets_of(rows)
    marks = np.load(lp.RESULTS / "r515" / "pages.npy", allow_pickle=True)
    wide = [
        {**r, "clusters": any(m[5] >= 10 for x in marks[int(r["image"])]["rows"] for m in x["marks"])} for r in rows
    ]
    return sets | {"wide cluster": b.sets_of(wide)["cluster"]}


def main() -> None:
    """Run the STAGE env stage: controls, plants or real."""
    rng = np.random.default_rng(517)
    stage = os.environ["STAGE"]
    c, lay = s1.unsolved()
    if stage == "real":
        rules_clean()
        print(test(features(c, lay=lay), real_sets(lay), rng, REPS), flush=True)
        return
    english_flat = s1.english_controls(lay)["C1 uniform key, skip"]
    got = test(features(english_flat, lay=lay), random_sets(rng), rng, 4000)
    print(f"control: max {got['max']:.2f}, bar {got['bar']:.2f}", flush=True)
    if stage != "plants":
        return
    for second in FLAT:
        top = []
        for _ in range(PLANTS):
            q, cuts = plant("uniform", second, lay, rng, 9)
            top.append(max(test(features(q, lay=lay), {"plant": cuts}, rng, 300)["z"]["plant"].values()))
        hits = sum(t >= got["bar"] for t in top)
        print(f"uniform / {second}: {hits}/{PLANTS}, z", np.round(top, 1).tolist(), flush=True)


def random_sets(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Return random page boundary sets of equal counts."""
    return {f"set {k}": rng.permutation(np.arange(1, 55))[:k] for k in (6, 8, 9, 10, 18)}


if __name__ == "__main__":
    main()
