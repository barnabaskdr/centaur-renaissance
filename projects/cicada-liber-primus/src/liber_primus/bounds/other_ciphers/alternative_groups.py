"""Roadmap #011: doublet-avoiding ciphers outside addition mod 29. #011.1 bounds XOR on the 5-bit rune index and
multiplication in Z29* by the rarest difference, then fingerprints the unexcluded ones. #011.2 fingerprints
homophonic tables that redraw a homophone equal to the previous rune.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.alternative_groups
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from liber_primus.bounds.other_ciphers import alberti_disk as la
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N = lp.N
OBSERVED = 0.0066
TEXTS = 200
TUNE_TEXTS = 30
MS = (12, 16, 20, 24)
Z = 3.29  # two-sided 99.9% normal quantile for the fixed-rune share check
WORKERS = 12


@dataclass(frozen=True, slots=True)
class Variant:
    family: str  # xor, mult, add, homophonic
    r: int = -1  # mult: the fixed rune
    m: int = 0  # homophonic: how many runes get homophone sets


def to_unit(r: int) -> tuple[np.ndarray, np.ndarray]:
    """Return rune → Z29* value (0 for the fixed rune r) and its inverse over 1–28."""
    fwd = np.zeros(N, dtype=np.int64)
    others = [x for x in range(N) if x != r]
    fwd[others] = np.arange(1, N)
    inv = np.zeros(N, dtype=np.int64)
    inv[1:] = others
    return fwd, inv


def op_diffs(v: Variant, *, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each pair's operation-difference and a mask of pairs that can form a ciphertext doublet."""
    a, b = s[:-1], s[1:]
    if v.family == "xor":
        return a ^ b, np.ones(len(a), dtype=bool)
    if v.family == "add":
        return (b - a) % N, np.ones(len(a), dtype=bool)
    fwd, _ = to_unit(r=v.r)
    ok = (a != v.r) & (b != v.r)
    d = np.zeros(len(a), dtype=np.int64)
    d[ok] = (fwd[b[ok]] * pow_inv(fwd[a[ok]])) % N
    return d, ok


def pow_inv(x: np.ndarray) -> np.ndarray:
    """Return the modular inverses mod 29 of an array."""
    return np.array([pow(int(v), -1, N) for v in x], dtype=np.int64)


def bound(v: Variant, *, s: np.ndarray) -> tuple[float, int]:
    """Return the lowest doublet share any key law can give, and the plaintext difference that gives it."""
    d, ok = op_diffs(v=v, s=s)
    size = 32 if v.family == "xor" else N
    counts = np.bincount(d[ok], minlength=size).astype(float)
    if v.family == "mult":
        counts[0] = np.inf  # ratio 0 cannot occur between units
        fixed = float(((s[:-1] == v.r) & (s[1:] == v.r)).sum())
        k = int(counts.argmin())
        return (fixed + counts[k]) / (len(s) - 1), k
    k = int(counts.argmin())
    return counts[k] / (len(s) - 1), k


def solved_english() -> np.ndarray:
    """Return the solved plaintext runes as one array."""
    return np.array([r for ws in lp.plain_segments() for w in ws for r in w])


def encipher_group(v: Variant, *, p: np.ndarray, first: np.ndarray, dstar: int, eps: float, rng) -> np.ndarray:
    """Key differences are dstar with probability 1 − eps, else uniform; the key restarts at random each segment."""
    out = np.empty_like(p)
    fwd, inv = to_unit(r=v.r) if v.family == "mult" else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    k = 0
    for i in range(len(p)):
        start = bool(first[i])
        while True:
            if start:
                k = int(rng.integers(32)) if v.family == "xor" else int(rng.integers(1, N))
            else:
                noise = rng.random() < eps
                if v.family == "xor":
                    k ^= int(rng.integers(32)) if noise else dstar
                elif v.family == "add":
                    k = (k + (int(rng.integers(N)) if noise else N - dstar)) % N  # a doublet needs Δk = −Δp
                else:
                    k = (k * (int(rng.integers(1, N)) if noise else pow(dstar, -1, N))) % N
            if v.family == "xor":
                c = int(p[i]) ^ k
                if c < N:
                    break
                start = False  # an overflow consumes the key element; the key steps on
                continue
            c = (int(p[i]) + k) % N if v.family == "add" else int(p[i]) if p[i] == v.r else int(inv[fwd[p[i]] * k % N])
            break
        out[i] = c
    return out


def table(m: int, freq: np.ndarray, rng) -> list[np.ndarray]:
    """Return each plaintext rune's homophone set over the 29 symbols."""
    top = np.argsort(-freq)[:m]
    share = freq[top] / freq[top].sum() * N
    n = np.maximum(np.floor(share).astype(int), 1)
    while n.sum() < N:
        n[int(np.argmax(share - n))] += 1
    while n.sum() > N:
        n[int(np.argmax(np.where(n > 1, n - share, -np.inf)))] -= 1
    syms = rng.permutation(N)
    sets, at = [np.empty(0, dtype=np.int64)] * N, 0
    for rune, cnt in zip(top, n, strict=True):
        sets[rune] = syms[at : at + cnt]
        at += cnt
    for rune in set(range(N)) - set(top.tolist()):
        sets[rune] = np.array([int(rng.integers(N))])
    return sets


def encipher_homophonic(p: np.ndarray, *, sets: list[np.ndarray], a: float, rng) -> np.ndarray:
    """Encipher with homophone sets, redrawing a homophone equal to the previous rune with probability a."""
    out = np.empty_like(p)
    prev = -1
    for i, x in enumerate(p):
        s = sets[int(x)]
        c = int(s[rng.integers(len(s))])
        if c == prev and len(s) > 1 and rng.random() < a:
            rest = s[s != prev]
            c = int(rest[rng.integers(len(rest))])
        out[i] = prev = c
    return out


def unigram_ioc(c: np.ndarray) -> float:
    """Return the unigram index of coincidence of a rune array, scaled by 29."""
    n = np.bincount(c, minlength=N)
    return float((n * (n - 1)).sum() / (len(c) * (len(c) - 1)) * N)


def fp(c: np.ndarray, ws: np.ndarray) -> dict[str, float]:
    """Return the layout fingerprint of a ciphertext plus its unigram IoC."""
    return la.fp_one(c=c, ws=ws) | {"unigram IoC": unigram_ioc(c=c)}


def simulate(v: Variant, *, x: float, extra: int, texts: int, seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Simulate ciphertexts of English windows under a variant with the given key-step parameter."""
    rng = np.random.default_rng(seed)
    stream, ws_all = la.english_text()
    n = len(la.T.c)
    first = la.T.starts["segment"]
    freq = np.bincount(stream, minlength=N) / len(stream)
    sims, wss = [], []
    for o in rng.integers(0, len(stream) - n, size=texts):
        p = stream[o : o + n]
        if v.family == "homophonic":
            c = encipher_homophonic(p=p, sets=table(m=v.m, freq=freq, rng=rng), a=x, rng=rng)
        else:
            c = encipher_group(v=v, p=p, first=first, dstar=extra, eps=x, rng=rng)
        sims.append(c)
        wss.append(ws_all[o : o + n])
    return sims, wss


def share(sims: list[np.ndarray]) -> float:
    """Return the mean doublet share of the simulated texts within segments."""
    pair = ~la.T.starts["segment"][1:]
    return float(np.mean([np.mean((c[1:] == c[:-1])[pair]) for c in sims]))


def tune(v: Variant, *, extra: int) -> tuple[float, float]:
    """Bisect eps (group: more noise, more doublets) or a (homophonic: more redraws, fewer) to the observed share."""
    lo, hi = 0.0, 1.0
    rising = v.family != "homophonic"
    edge = share(simulate(v=v, x=0.0 if rising else 1.0, extra=extra, texts=TUNE_TEXTS, seed=1)[0])
    if edge > OBSERVED:
        return (0.0 if rising else 1.0), edge
    for _ in range(12):
        mid = (lo + hi) / 2
        s = share(simulate(v=v, x=mid, extra=extra, texts=TUNE_TEXTS, seed=1)[0])
        if (s < OBSERVED) == rising:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    return x, share(simulate(v=v, x=x, extra=extra, texts=TUNE_TEXTS, seed=1)[0])


def fingerprint_variant(item: tuple[Variant, int]) -> tuple:
    """Tune a variant to the observed doublet share and list the fingerprint statistics it misses."""
    v, extra = item
    x, sh = tune(v=v, extra=extra)
    sims, wss = simulate(v=v, x=x, extra=extra, texts=TEXTS, seed=2)
    fps = [fp(c=c, ws=w) for c, w in zip(sims, wss, strict=True)]
    obs = fp(c=la.T.c, ws=la.T.starts["word"])
    keys = [k for k in fps[0] if k != "pairs"]
    bad = [
        k
        for k in keys
        if not np.percentile([f[k] for f in fps], 2.5) <= obs[k] <= np.percentile([f[k] for f in fps], 97.5)
    ]
    return v, x, sh, bad


def main() -> None:
    """Bound XOR and multiplication, fingerprint the unexcluded variants and the homophonic tables."""
    c, _ = s1.unsolved()
    pp, _ = la.english_text()
    se = solved_english()
    obs_share = np.bincount(c, minlength=N) / len(c)
    pp_share = np.bincount(pp, minlength=N) / len(pp)
    print(f"python {sys.version.split()[0]}; unsolved runes {len(c)}; P&P runes {len(pp)}; solved English {len(se)}")
    print(f"observed unigram IoC {unigram_ioc(c=c):.4f}; fingerprint target layout {len(la.T.c)} runes")

    todo = []
    for v in [Variant("add"), Variant("xor")] + [Variant("mult", r=r) for r in range(N)]:
        b_pp, d_pp = bound(v=v, s=pp)
        b_se, _ = bound(v=v, s=se)
        note = ""
        if v.family == "mult":
            sd = np.sqrt(obs_share[v.r] * (1 - obs_share[v.r]) / len(c))
            if abs(pp_share[v.r] - obs_share[v.r]) > Z * sd:
                note = f"; fixed rune share {pp_share[v.r]:.4f} vs observed {obs_share[v.r]:.4f}: excluded"
        closed = b_pp >= OBSERVED and b_se >= OBSERVED
        label = f"{v.family}" + (f" r={v.r}" if v.family == "mult" else "")
        print(
            f"N1 bound {label}: P&P {b_pp:.4f} (difference {d_pp}), solved English {b_se:.4f}"
            f"{'; excluded by the bound' if closed else ''}{note}"
        )
        if not closed and not note and v.family != "add":
            todo.append((v, d_pp))
    todo += [(Variant("homophonic", m=m), 0) for m in MS]
    print(f"fingerprint runs: {len(todo)}")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for v, x, sh, bad in pool.map(fingerprint_variant, todo):
            verdict = f"fails {bad}" if bad else "SURVIVES"
            print(f"fingerprint {v}: tuned {x:.4f}, doublet share {sh:.4f}; {verdict}", flush=True)


if __name__ == "__main__":
    main()
