"""Roadmap #016.5–#016.7 and #016.9: fixed block ciphers by repeated aligned blocks, linear ciphertext feedback with
any coefficients by the inverse's IoC, whether the skip-rule beam recovers text whose doublets were deleted after
enciphering, and the within-word lag-5 echo by segment, by word length and in LP1's enciphered pages.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.other_ciphers.block_and_feedback_ciphers
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.community_hypotheses import cheapest_untested_claims as t22
from liber_primus.statistics.lag_and_period_scans import within_word_lag_matches as t27b

N = lp.N
SHUFFLES = 200
DELETE = 0.81


def block_repeats(c: np.ndarray, *, n: int, o: int) -> int:
    """Count repeated aligned blocks of length n at offset o."""
    b = c[o : o + (len(c) - o) // n * n].reshape(-1, n)
    return len(b) - len(np.unique(b, axis=0))


def block_stats(c: np.ndarray) -> np.ndarray:
    """Return the repeated-block counts for every block length 2-10 and offset."""
    return np.array([block_repeats(c=c, n=n, o=o) for n in range(2, 11) for o in range(n)])


def block_z(c: np.ndarray, *, rng: np.random.Generator) -> tuple[float, float, tuple[int, int]]:
    """Return the best z over (n, offset), its family-wise p against the shuffles' own best z, and where it is."""
    real = block_stats(c)
    null = np.array([block_stats(rng.permutation(c)) for _ in range(SHUFFLES)])
    mu, sd = null.mean(0), np.maximum(null.std(0), 0.5)
    z = (real - mu) / sd
    nz = ((null - mu) / sd).max(1)
    where = [(n, o) for n in range(2, 11) for o in range(n)][int(z.argmax())]
    return float(z.max()), float((nz >= z.max()).mean()), where


def hill(p: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Encipher a rune stream with a random invertible 3x3 Hill matrix mod 29."""
    while True:
        m = rng.integers(0, N, (3, 3))
        if round(np.linalg.det(m)) % N:
            break
    b = p[: len(p) // 3 * 3].reshape(-1, 3)
    return (b @ m.T % N).ravel()


def u5(rng: np.random.Generator) -> None:
    """Test fixed block ciphers on each unsolved segment, with a Hill control."""
    plain = np.concatenate([np.array([r for w in ws for r in w]) for ws in lp.plain_segments()])
    zc, pc, wc = block_z(c=hill(p=plain, rng=rng), rng=rng)
    print(f"U5 fixed block ciphers, n 2-10 at every offset; Hill 3x3 control z {zc:.1f} at {wc}, p {pc:.3f}")
    segs = t22.seg_words()
    for s, ws in segs.items():
        z, p, where = block_z(c=t22.seg_stream(ws), rng=rng)
        print(
            f"   segment {s}: best z {z:.2f} at (n, offset) {where}; family-wise p {p:.3f}; pass {p < 0.05 / len(segs)}"
        )


def ioc_rows(p: np.ndarray) -> np.ndarray:
    """Return the normalised IoC of each row of p."""
    m, n = p.shape
    cnt = np.bincount((p + N * np.arange(m)[:, None]).ravel(), minlength=m * N).reshape(m, N)
    return (cnt * (cnt - 1)).sum(1) / (n * (n - 1)) * N


def feedback_best(c: np.ndarray) -> tuple[float, str]:
    """Return the best inverse IoC over linear order-3 ciphertext feedback coefficients and its label."""
    a = np.arange(N)
    best = (0.0, "")
    c1, c2, c3 = c[2:-1], c[1:-2], c[:-3]
    for a1 in range(N):
        for a2 in range(N):
            base = (c[3:] - a1 * c1 - a2 * c2) % N
            v = ioc_rows((base[None, :] - a[:, None] * c3[None, :]) % N)
            if v.max() > best[0]:
                best = (float(v.max()), f"lags 1-3 coefficients {a1}, {a2}, {int(v.argmax())}")
    for lb in range(2, 11):
        for la in range(1, lb):
            ca, cb, cc = c[lb - la : len(c) - la], c[: len(c) - lb], c[lb:]
            for a1 in range(1, N):
                v = ioc_rows((cc[None, :] - a1 * ca[None, :] - a[:, None] * cb[None, :]) % N)
                if v.max() > best[0]:
                    best = (float(v.max()), f"lags {la}, {lb} coefficients {a1}, {int(v.argmax())}")
    return best


def u6(rng: np.random.Generator) -> None:
    """Test linear ciphertext feedback on the unsolved stream against shuffles, with a planted control."""
    plain = np.concatenate([np.array([r for w in ws for r in w]) for ws in lp.plain_segments()])
    c = list(plain[:3])
    for x in plain[3:]:
        c.append((x + 5 * c[-1] + 17 * c[-3]) % N)
    ctrl = feedback_best(np.array(c))
    stream = np.concatenate([t22.seg_stream(ws) for ws in t22.seg_words().values()])
    real = feedback_best(stream)
    null = [feedback_best(rng.permutation(stream))[0] for _ in range(SHUFFLES)]
    print(f"U6 linear ciphertext feedback ({N**3} three-tap and {45 * 28 * 29} two-tap transforms, pooled segments)")
    print(f"   control (5, 0, 17) best {ctrl[0]:.3f} ({ctrl[1]}); real best {real[0]:.4f} ({real[1]})")
    print(f"   shuffle max {max(null):.4f}; pass {real[0] > max(null)}")


def delete_encipher(plain: list[int], *, k: list[int], off: int, rng: np.random.Generator) -> list[int]:
    """Encipher c = p + k and delete a would-be doublet's second rune at DELETE, the key running on."""
    out, j = [], off
    for pr in plain:
        c = (pr + k[j % len(k)]) % N
        j += 1
        if out and c == out[-1] and rng.random() < DELETE:
            continue
        out.append(c)
    return out


def u7(rng: np.random.Generator) -> None:
    """Test whether the skip-rule beam recovers text whose doublets were deleted after enciphering."""
    segs = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram([x for n, x in enumerate(segs) if n != 3])
    plain = segs[3][: k1.HEAD + 20]
    scores, skip = [], []
    for _t in range(10):
        k = [int(x) for x in rng.integers(0, N, 97)]
        c = delete_encipher(plain=plain, k=k, off=0, rng=rng)[: k1.HEAD]
        scores.append(k1.cyclic_search(c=c, k=k, model=model)[0])
        skip.append(k1.cyclic_search(c=k1.encipher(plain=plain[: k1.HEAD], k=np.array(k), off=0), k=k, model=model)[0])
    ok = sum(s >= k1.HIT for s in scores)
    print(f"U7 doublet deletion: skip-rule beam on 10 deletion controls {np.round(scores, 3)}; {ok}/10 reach the line")
    print(f"   same keys under the skip rule {np.round(skip, 3)}; covered {ok >= 9}")


def u9(rng: np.random.Generator) -> None:
    """Compare the within-word lag-5 match rate by group with a simulated chain."""
    print("U9 within-word lag-5 match rate against a simulated chain with the same rune frequencies (descriptive)")
    groups = {f"segment {s}": ws for s, ws in t22.seg_words().items()}
    allw = [w for ws in t22.seg_words().values() for w in ws]
    for lo, hi in ((6, 7), (8, 9), (10, 99)):
        groups[f"unsolved words of {lo}-{hi} runes"] = [w for w in allw if lo <= len(w) <= hi]
    segs = lp.segments()
    groups["LP1 enciphered (segments 0, 1, 3, 5)"] = [w for i in (0, 1, 3, 5) for w in segs[i][0]]
    for name, ws in groups.items():
        flat = np.array([r for w in ws for r in w])
        if len(flat) < 200:
            continue
        q = np.bincount(flat, minlength=N) / len(flat)
        sims = t27b.simulate(q=q, n=len(flat), rng=rng)[:200]
        cuts = np.cumsum([len(w) for w in ws])[:-1]
        nul = np.array([t22.within_rate([list(x) for x in np.split(s, cuts)], d=5) for s in sims])
        obs = t22.within_rate(ws, d=5)
        print(f"   {name}: {obs:.4f} against {nul.mean():.4f} (sd {nul.std():.4f}); upper p {(nul >= obs).mean():.3f}")


def main() -> None:
    """Run the U7, U9, U5 and U6 tests."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; shuffles {SHUFFLES}; hit at ≥ {k1.HIT}")
    u7(rng)
    u9(rng)
    u5(rng)
    u6(rng)


if __name__ == "__main__":
    main()
