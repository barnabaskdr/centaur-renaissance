"""Round #514: statistics the record never ran, on doublet-matched nulls: order-free (U1), numbered spectra and
generator geometry (U2), runes as shapes and surfaces (U3). Null rows are saved so plants share them. STAGE picks
one step: check, time, C1, C3, plants, real, extend, follow. Rules: #514.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.untried_statistics_battery
"""

import dataclasses
import functools
import itertools
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import erfc, gammaincc

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.ubuntu_libc_generators import glibc_rand
from liber_primus.statistics.grid_and_geometry import bit_projections as r262_bits
from liber_primus.statistics.shared_machinery import comparable_ciphers_battery as s2
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import rune_shape_features as r514_shape

N = lp.N
NULLS = 2000
EXTENDED = 24000
CHUNKS = 24
PARTS = ("U1", "U2", "U3")
Q = 1 - 0.005 / len(PARTS)
BAND = 0.5
PLANTS = 10
SKIP = 0.81
OUT = lp.RESULTS / "r514"
P = np.array(lp.primes(N))
RAMP = np.exp(2j * np.pi * np.outer(np.arange(1, 15), np.arange(N)) / N)
LONGEST_RUN = (np.array([4, 5, 6, 7, 8, 9]), np.array([0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]))
PROJECTIONS = np.array(list(r262_bits.PROJECTIONS.values()))


def solved_character() -> int:
    """Pick the Z29 character with the largest mean on the solved plaintext, the one a key's phase survives best in."""
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    return int(np.abs(RAMP[:, plain].mean(axis=1)).argmax())


BEST = solved_character()


def phi(x: float) -> float:
    """Return the standard normal distribution function."""
    return 0.5 * erfc(-x / math.sqrt(2))


def block_frequency(bits: np.ndarray, *, m: int) -> tuple[float, float]:
    """NIST SP 800-22 section 2.2."""
    pi = bits[: len(bits) // m * m].reshape(-1, m).mean(axis=1)
    chi = float(4 * m * ((pi - 0.5) ** 2).sum())
    return chi, float(gammaincc(len(pi) / 2, chi / 2))


def cusum(bits: np.ndarray) -> tuple[float, float]:
    """NIST SP 800-22 section 2.13, forward."""
    n, z = len(bits), float(np.abs(np.cumsum(2 * bits - 1)).max())
    a = sum(
        phi((4 * k + 1) * z / math.sqrt(n)) - phi((4 * k - 1) * z / math.sqrt(n))
        for k in range(int((-n / z + 1) / 4), int((n / z - 1) / 4) + 1)
    )
    b = sum(
        phi((4 * k + 3) * z / math.sqrt(n)) - phi((4 * k + 1) * z / math.sqrt(n))
        for k in range(int((-n / z - 3) / 4), int((n / z - 1) / 4) + 1)
    )
    return z, float(1 - a + b)


def longest_run(bits: np.ndarray, *, m: int, classes: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """NIST SP 800-22 section 2.4: longest run of ones per block, binned into the suite's classes."""
    cuts, pi = classes
    blocks = bits[: len(bits) // m * m].reshape(-1, m)
    pad = np.pad(blocks, ((0, 0), (1, 1)))
    run = [int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max(initial=0)) for d in np.diff(pad, axis=1)]
    v = np.bincount(np.clip(np.array(run), cuts[0], cuts[-1]) - cuts[0], minlength=len(cuts))
    chi = float(((v - len(blocks) * pi) ** 2 / (len(blocks) * pi)).sum())
    return chi, float(gammaincc((len(cuts) - 1) / 2, chi / 2))


def spectral(bits: np.ndarray) -> tuple[float, float]:
    """NIST SP 800-22 section 2.6 as in revision 1a: discrete Fourier transform test."""
    n = len(bits)
    mag = np.abs(np.fft.fft(2.0 * bits - 1))[: n // 2]
    d = ((mag < math.sqrt(math.log(1 / 0.05) * n)).sum() - 0.95 * n / 2) / math.sqrt(n * 0.95 * 0.05 / 4)
    return float(d), float(erfc(abs(d) / math.sqrt(2)))


def bits_stats(c: np.ndarray) -> dict[str, float]:
    """Return the bit-projection statistics of a ciphertext."""
    out = {}
    for i, name in enumerate(r262_bits.PROJECTIONS):
        b = PROJECTIONS[i][c]
        out[f"U2 bits {name}, block frequency"] = block_frequency(b, m=128)[0]
        out[f"U2 bits {name}, cumulative sum"] = cusum(b)[0]
        out[f"U2 bits {name}, longest run"] = math.log(longest_run(b, m=128, classes=LONGEST_RUN)[0])
        out[f"U2 bits {name}, spectrum"] = spectral(b)[0]
    return out


def reversal(t: np.ndarray, *, axes: tuple[int, int]) -> float:
    """Return the reversal asymmetry of a table over two axes."""
    s = t + np.swapaxes(t, *axes)
    return float((((t - np.swapaxes(t, *axes)) ** 2)[s > 0] / s[s > 0]).sum() / 2)


def alternation(c: np.ndarray) -> float:
    """Raddum-Sýs pairs: restrict the stream to two runes and sum the squared z of its same-rune adjacencies."""
    n, total = np.bincount(c, minlength=N), 0.0
    for a, b in itertools.combinations(range(N), 2):
        x = c[(c == a) | (c == b)]
        if not (n[a] and n[b]):
            continue
        m, p = len(x) - 1, (n[a] ** 2 + n[b] ** 2) / (n[a] + n[b]) ** 2
        total += float(((x[1:] == x[:-1]).sum() - m * p) ** 2 / (m * p * (1 - p)))
    return total


def coupon(c: np.ndarray) -> float:
    """Return the mean coupon-collector length of a ciphertext."""
    seen, length, done = 0, 0, []
    for r in c.tolist():
        seen |= 1 << r
        length += 1
        if seen == (1 << N) - 1:
            done.append(length)
            seen, length = 0, 0
    return float(np.mean(done)) if done else float(len(c))


def thirds(lay) -> tuple[np.ndarray, np.ndarray]:
    """Return each rune's band down its page and across its line, 0 to 2."""
    line = np.cumsum(lay.line_start)
    pages = np.cumsum(lay.page_start)
    first = np.minimum.reduceat(line, np.flatnonzero(lay.page_start))[pages - 1]
    last = np.maximum.reduceat(line, np.flatnonzero(lay.page_start))[pages - 1]
    down = (3 * (line - first) / (last - first + 1)).astype(int)
    start = np.flatnonzero(lay.line_start)
    size = np.diff(np.r_[start, len(line)])
    pos = np.arange(len(line)) - start[line - 1]
    return down, (3 * pos / size[line - 1]).astype(int)


def entropy(t: np.ndarray) -> np.ndarray:
    """Return the entropy of each row of counts."""
    return -(t * np.log(np.where(t > 0, t, 1) / t.sum(axis=-1, keepdims=True))).sum(axis=-1)


def stats_order(c: np.ndarray, lay) -> dict[str, float]:
    """Return the order-free statistics of a ciphertext."""
    same = lay.seg[1:] == lay.seg[:-1]
    both = same[1:] & same[:-1]
    t2 = np.bincount(c[:-1][same] * N + c[1:][same], minlength=N**2).reshape(N, N).astype(float)
    tri = c[:-2][both] * N**2 + c[1:-1][both] * N + c[2:][both]
    t3 = np.bincount(tri, minlength=N**3).reshape(N, N, N).astype(float)
    page = np.cumsum(lay.page_start) - 1
    by_page = np.bincount(page * N + c, minlength=(page[-1] + 1) * N).reshape(-1, N).astype(float)
    freq = by_page / by_page.sum(axis=1, keepdims=True)
    cum = np.cumsum(np.eye(N)[c], axis=0)[199:-200:50]
    left, right = cum, cum[-1:] * 0 + np.bincount(c, minlength=N) - cum
    split = entropy(np.bincount(c, minlength=N).astype(float)) - entropy(left) - entropy(right)
    x = ((c[1:] == c[:-1]) & same).astype(float)
    walk = np.cumsum(x - x.mean())
    down, across = thirds(lay)
    blocks = c[: len(c) // 8 * 8].reshape(-1, 8)
    return {
        "U1 reversal asymmetry, bigrams": reversal(t2, axes=(0, 1)),
        "U1 reversal asymmetry, trigrams": reversal(t3, axes=(0, 2)),
        "U1 Kullback chi, adjacent pages": float((freq[1:] * freq[:-1]).sum(axis=1).mean()),
        "U1 largest split, Jensen-Shannon": float(split.max()),
        "U1 doublet cumulative sum, range": float(walk.max() - walk.min()),
        "U1 rune by band down the page": s1.chi2_table(np.bincount(down * N + c, minlength=3 * N).reshape(3, N)),
        "U1 rune by third of the line": s1.chi2_table(np.bincount(across * N + c, minlength=3 * N).reshape(3, N)),
        "U1 pair alternation": alternation(c),
        "U1 poker, distinct in eight": float((np.diff(np.sort(blocks, axis=1), axis=1) != 0).mean()),
        "U1 coupon collector": coupon(c),
    }


def periodogram(v: np.ndarray) -> float:
    """Return the log peak of the periodogram of a series."""
    return float(np.log((np.abs(np.fft.fft(v - v.mean(), 2**15)) ** 2).max() / len(v)))


def tuple_spectrum(c: np.ndarray) -> float:
    """Return the largest Fourier coefficient of the 4-tuple counts."""
    w = np.lib.stride_tricks.sliding_window_view(c, 4) @ N ** np.arange(4)
    f = np.abs(np.fft.fftn(np.bincount(w, minlength=N**4).reshape((N,) * 4).astype(float)))
    f[0, 0, 0, 0] = 0
    return float(f.max())


def gowers(c: np.ndarray) -> tuple[float, float]:
    """Return the Gowers norm statistics of a ciphertext."""
    f = RAMP[BEST][c]
    f = f - f.mean()
    moment, top = 0.0, 0.0
    for h in range(1, 201):
        a = np.abs(np.fft.fft(f[h:] * f[:-h].conj(), 2**14)) ** 2
        moment += float((a**2).sum())
        top = max(top, float(a.max()))
    return moment, top


def jumps(s: np.ndarray) -> tuple[float, float]:
    """Berlekamp-Massey as in s1_battery.bm_gf29, keeping each change of complexity."""
    n = len(s)
    c, b = np.zeros(n + 1, dtype=np.int64), np.zeros(n + 1, dtype=np.int64)
    c[0] = b[0] = 1
    big_l, m, bb, hops = 0, 1, 1, []
    for i in range(n):
        d = int((s[i] + c[1 : big_l + 1] @ s[i - big_l : i][::-1]) % N) if big_l else int(s[i] % N)
        if d == 0:
            m += 1
            continue
        coef = d * pow(bb, N - 2, N) % N
        t = c.copy()
        c[m:] = (c[m:] - coef * b[: n + 1 - m]) % N
        if 2 * big_l <= i:
            hops.append(i + 1 - 2 * big_l)
            big_l, b, bb, m = i + 1 - big_l, t, d, 1
        else:
            m += 1
    return float(len(hops)), float(max(hops))


def ordinal(c: np.ndarray) -> float:
    """Return the chi-square of the ordinal patterns of 4-runs."""
    w = np.lib.stride_tricks.sliding_window_view(c, 4)
    w = w[(np.diff(np.sort(w, axis=1), axis=1) != 0).all(axis=1)]
    code = np.argsort(w, axis=1) @ 4 ** np.arange(4)
    return s1.chi2_flat(np.unique(code, return_counts=True)[1].astype(float))


def maxoft(c: np.ndarray) -> float:
    """Return the chi-square of the maxima of runs of five."""
    top = c[: len(c) // 5 * 5].reshape(-1, 5).max(axis=1)
    e = len(top) * ((np.arange(1, N + 1) / N) ** 5 - (np.arange(N) / N) ** 5)
    keep = e >= 5
    return float(((np.bincount(top, minlength=N)[keep] - e[keep]) ** 2 / e[keep]).sum())


def birthday(c: np.ndarray) -> float:
    """Return the birthday-spacing count of 6-tuples."""
    cells = np.sort(c[: len(c) // 6 * 6].reshape(-1, 6) @ N ** np.arange(6))
    gaps = np.sort(np.diff(cells))
    return float((np.diff(gaps) == 0).sum())


def stats_numbered(c: np.ndarray, lay) -> dict[str, float]:
    """Return the numbered spectra and generator statistics."""
    seg = np.argmax(np.bincount(lay.seg - lay.seg.min()))
    hops, top = jumps(c[lay.seg - lay.seg.min() == seg][:2000])
    u3, peak = gowers(c)
    v = RAMP[:, c]
    v = v - v.mean(axis=1, keepdims=True)
    words = np.add.reduceat(P[c].astype(float), np.flatnonzero(lay.word_start))
    return {
        "U2 character periodogram, largest over 14 characters": float(
            np.log((np.abs(np.fft.fft(v, 2**15, axis=1)) ** 2).max() / len(c))
        ),
        "U2 prime values, periodogram": periodogram(P[c].astype(float)),
        "U2 word sums, periodogram": periodogram(words),
        "U2 four-tuple spectrum, largest coefficient": tuple_spectrum(c),
        "U2 Gowers U3 over shifts to 200": u3,
        "U2 quadratic phase over shifts to 200": math.log(peak),
        "U2 complexity jumps, count": hops,
        "U2 complexity jumps, largest": top,
        "U2 ordinal patterns of four": ordinal(c),
        "U2 maximum of five": maxoft(c),
        "U2 birthday spacings, six-tuples": birthday(c),
    } | bits_stats(c)


def stats_all(c: np.ndarray, lay, shape: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the order, numbered and shape statistics."""
    return stats_order(c, lay) | stats_numbered(c, lay) | r514_shape.stats_shape(c, lay=lay, shape=shape)


def calibrate(c: np.ndarray, *, lay: s1.Layout, seed: int) -> tuple[np.ndarray, float]:
    """Return the frequencies and redraw rate that s1_battery.battery fits, a mean-match against 200 null texts."""
    same = lay.seg[1:] == lay.seg[:-1]
    dbl = int((c[1:][same] == c[:-1][same]).sum())
    freq = np.bincount(c, minlength=N) / len(c)
    rate = max(0.0, 1 - dbl / (same.sum() * (freq**2).sum()))
    rng = np.random.default_rng(seed + 10**6)
    got = np.mean(
        [
            (lambda x: (x[1:][same] == x[:-1][same]).sum())(s1.null_text(rng, lay=lay, freq=freq, rate=rate))
            for _ in range(200)
        ]
    )
    return freq, min(1.0, max(0.0, 1 - (1 - rate) * dbl / got))


def null_rows(
    c: np.ndarray, *, lay: s1.Layout, n: int, seed: int, fn, euler: bool = False
) -> tuple[list[str], np.ndarray]:
    """Return the statistic names and null rows over the process pool."""
    freq, rate = calibrate(c, lay=lay, seed=seed)
    with ProcessPoolExecutor(max_workers=12) as pool:
        args = [(seed + i, lay, freq, rate, n // CHUNKS, fn, None, c if euler else None) for i in range(CHUNKS)]
        rows = [r for rs in pool.map(s1.job, args) for r in rs]
    keys = list(rows[0])
    return keys, np.array([[r[k] for k in keys] for r in rows])


def fitted(
    keys: list[str], *, arr: np.ndarray, q: float = Q, lenient: bool = False
) -> dict[str, tuple[np.ndarray, np.ndarray, float, np.ndarray]]:
    """Fit mean and sd on half the rows and each part's line on the other half, stopping on a constant statistic."""
    half = len(arr) // 2
    mu, sd = arr[:half].mean(axis=0), arr[:half].std(axis=0, ddof=1)
    bad = [k for k, s in zip(keys, sd, strict=True) if not (np.isfinite(s) and s > 0)]
    if bad and not lenient:
        raise SystemExit(f"constant or undefined under the null: {bad}")
    if bad:
        print(f"left out of this control, constant on its own null: {bad}", flush=True)
        sd = np.where(np.isin(keys, bad), np.inf, sd)
    out = {}
    for part in PARTS:
        at = np.array([k.startswith(part) for k in keys])
        line = float(np.quantile(np.abs((arr[half:, at] - mu[at]) / sd[at]).max(axis=1), q))
        out[part] = (mu, sd, line, at)
    return out


def save(name: str, keys: list[str], arr: np.ndarray) -> None:
    """Save a null table as compressed arrays."""
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", keys=np.array(keys), arr=arr)


def load(name: str) -> tuple[list[str], np.ndarray]:
    """Return the statistic names and null table saved under a name."""
    z = np.load(OUT / f"{name}.npz")
    return z["keys"].tolist(), z["arr"]


def mixed_layout(lay: s1.Layout, *, ws: np.ndarray) -> s1.Layout:
    """Keep English word starts but the real pages and lines, so page and line statistics see LP2's sizes."""
    clay = s1.control_layout(lay=lay, ws=ws)
    return dataclasses.replace(clay, page=lay.page, page_start=lay.page_start, line_start=lay.line_start)


def lcg(rng: np.random.Generator, n: int) -> list[int]:
    """Return a linear congruential generator stream mod 29."""
    x, out = int(rng.integers(1, 2**31)), []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2**31
        out.append((x >> 16) % N)
    return out


def xorshift(rng: np.random.Generator, n: int) -> list[int]:
    """Return an xorshift generator stream mod 29."""
    x, out = int(rng.integers(1, 2**32)), []
    for _ in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(x % N)
    return out


def walk(rng: np.random.Generator, n: int, steps: list[int]) -> list[int]:
    """Return a random walk on the 29 runes with the given steps."""
    return (int(rng.integers(N)) + np.cumsum(rng.choice(steps, n))).__mod__(N).tolist()


def torus_walk(rng: np.random.Generator, n: int) -> list[int]:
    """Return a random walk on a 5 x 6 torus."""
    r, q = np.cumsum(rng.choice((-1, 0, 1), n)) % 5, np.cumsum(rng.choice((-1, 0, 1), n)) % 6
    return ((r * 6 + q) % N).tolist()


def phase(rng: np.random.Generator, n: int, power: int) -> list[int]:
    """Return runes from a phase of a power sequence."""
    return (N * (((0.1 + 0.8 * rng.random()) * np.arange(n, dtype=float) ** power) % 1)).astype(int).tolist()


def regime(rng: np.random.Generator, n: int) -> list[int]:
    """Return a stream whose last part uses only 20 runes."""
    a, b = rng.integers(0, N, n // 6), rng.permutation(N)[:20][rng.integers(0, 20, n - n // 6)]
    return np.r_[a, b].tolist()


KEYS = {
    "LCG": lcg,
    "glibc rand": lambda rng, n: [v % N for v in glibc_rand(seed=int(rng.integers(1, 2**31)), n=n)],
    "xorshift": xorshift,
    "hand walk": lambda rng, n: walk(rng, n, [-3, -2, -1, 1, 2, 3]),
    "one-way walk": lambda rng, n: walk(rng, n, [1, 2, 5]),
    "torus walk": torus_walk,
    "linear phase": lambda rng, n: phase(rng, n, 1),
    "quadratic phase": lambda rng, n: phase(rng, n, 2),
    "regime": regime,
}
AFTER = ("chained cipher", "shape-near cipher", "shape-avoiding cipher", "drifting cipher")


def after(kind: str, c: np.ndarray, rng: np.random.Generator, shape: dict[str, np.ndarray]) -> np.ndarray:
    """Apply a rule on the cipher itself: one-way chaining, a drift, or a pull to or from runes alike in shape."""
    c = c.copy()
    near = np.zeros((N, N), dtype=bool)
    near[shape["near"][0], shape["near"][1]] = True
    near |= near.T
    if kind == "drifting cipher":
        late = (np.arange(len(c)) > len(c) // 2) & (rng.random(len(c)) < 0.1)
        c[late] = rng.permutation(N)[:10][rng.integers(0, 10, int(late.sum()))]
        return c
    for i in range(1, len(c)):
        if kind == "chained cipher" and rng.random() < 0.1:
            c[i] = (c[i - 1] + 7) % N
        elif kind == "shape-near cipher" and rng.random() < 0.15:
            c[i] = rng.choice(np.argsort(shape["dist"][c[i - 1]])[1:4])
        elif kind == "shape-avoiding cipher" and near[c[i - 1], c[i]] and rng.random() < SKIP:
            c[i] = rng.choice(np.flatnonzero(~near[c[i - 1]] & (np.arange(N) != c[i - 1])))
    return c


def plant(kind: str, flat: np.ndarray, lay: s1.Layout, rng: np.random.Generator, shape: dict) -> np.ndarray:
    """Return the plaintext enciphered under the planted structure."""
    start = int(rng.integers(0, len(flat) - len(lay.seg)))
    plain, out = flat[start : start + len(lay.seg)], []
    for s in np.unique(lay.seg):
        p = plain[lay.seg == s].tolist()
        key = KEYS.get(kind, lambda g, n: g.integers(0, N, n).tolist())(rng, 3 * len(p) + 200)
        out += avoid.encipher(p, key=key, rule="skip key", rate=SKIP)
    c = np.array(out)
    return after(kind, c, rng, shape) if kind in AFTER else c


def check_suite() -> None:
    """Reproduce SP 800-22's worked values and a known circle and torus sample before anything else is believed."""
    pi100 = np.array(list(map(int, "".join(PI100))))
    run = np.array(list(map(int, RUN128)))
    got = {
        "block frequency": (block_frequency(pi100, m=10)[1], 0.706438),
        "cumulative sum": (cusum(pi100)[1], 0.219194),
        "longest run": (
            longest_run(run, m=8, classes=(np.arange(1, 5), np.array([0.2148, 0.3672, 0.2305, 0.1875])))[1],
            0.180609,
        ),
        "spectrum": (spectral(pi100)[1], 0.168669),
    }
    for k, (a, b) in got.items():
        print(f"NIST {k}: {a:.6f} against {b:.6f}", flush=True)
    rng = np.random.default_rng(514)
    t = rng.uniform(0, 2 * np.pi, (200, 2))
    circle = np.c_[np.cos(t[:, 0]), np.sin(t[:, 0])]
    torus = np.c_[np.cos(t[:, 0]), np.sin(t[:, 0]), np.cos(t[:, 1]), np.sin(t[:, 1])]
    for name, pts in (("circle", circle), ("torus", torus)):
        dgm = r514_shape.ripser(pts, maxdim=2)["dgms"]
        print(
            name,
            [
                np.round(np.sort(np.diff(d[np.isfinite(d[:, 1])], axis=1).ravel())[::-1][:3], 3).tolist()
                for d in dgm[1:]
            ],
            flush=True,
        )


PI100 = ("1100100100001111110110101010001000100001011010001100", "001000110100110001001100011001100010100010111000")
RUN128 = (
    "11001100000101010110110001001100111000000000001001001101010100010001"
    "001111010110100000001101011111001100111001101101100010110010"
)


def report(keys: list[str], *, z: np.ndarray, lines: dict) -> list[str]:
    """Print the statistics whose z passes each part line and return their names."""
    hits = []
    for part in PARTS:
        at, line = lines[part][3], lines[part][2]
        print(f"{part}: line |z| > {line:.2f} over {int(at.sum())} statistics", flush=True)
        for i in np.flatnonzero(at):
            over = abs(z[i]) > line
            hits += [keys[i]] if over else []
            print(f"  {z[i]:+7.2f}  {keys[i]}{'  DEPARTURE' if over else ''}", flush=True)
    return hits


def main() -> None:
    """Run the STAGE env step, default check."""
    stage = os.environ.get("STAGE", "check")
    shape = r514_shape.shape_table()
    fn = s1_fn(shape)
    c, lay = s1.unsolved()
    print(
        f"python {sys.version.split()[0]}; stage {stage}; family-wise 0.5% over {len(PARTS)} parts, q {Q:.5f}",
        flush=True,
    )
    ctl = s1.english_controls(lay=lay)
    ws = ctl.pop("_ws")
    mix = mixed_layout(lay, ws=ws)
    if stage == "check":
        check_suite()
        clay = s1.control_layout(lay=lay, ws=ws)
        s1.battery(
            name="reproduce part A control C1",
            c=ctl["C1 uniform key, skip"],
            lay=clay,
            n_null=s1.CONTROL_NULL,
            seed=500,
            fn=s2.stats_a,
            q=s2.Q,
        )
        keys, arr = null_rows(ctl["C1 uniform key, skip"], lay=clay, n=s1.CONTROL_NULL, seed=500, fn=s2.stats_a)
        half = len(arr) // 2
        obs = s2.stats_a(c=ctl["C1 uniform key, skip"], lay=clay)
        z = [(obs[k] - arr[:half, i].mean()) / arr[:half, i].std(ddof=1) for i, k in enumerate(keys)]
        print("runner z, same seeds:", " ".join(f"{v:+.2f}" for v in z), flush=True)
    elif stage == "time":
        rng = np.random.default_rng(1)
        freq, rate = calibrate(ctl["C1 uniform key, skip"], lay=mix, seed=1)
        for name, f in (
            ("order", stats_order),
            ("numbered", stats_numbered),
            ("shape", lambda c, lay: r514_shape.stats_shape(c, lay=lay, shape=shape)),
        ):
            t0 = time.perf_counter()
            for _ in range(20):
                f(s1.null_text(rng, lay=mix, freq=freq, rate=rate), mix)
            print(f"{name}: {(time.perf_counter() - t0) / 20:.3f} s per text", flush=True)
    elif stage in ("C1", "C3"):
        name = "C1 uniform key, skip" if stage == "C1" else "C3 substitution"
        keys, arr = null_rows(ctl[name], lay=mix, n=NULLS, seed=600 if stage == "C1" else 700, fn=fn)
        save(stage, keys, arr)
        lines = fitted(keys, arr=arr, lenient=stage == "C3")
        o = fn(c=ctl[name], lay=mix)
        report(
            keys, z=np.array([(o[k] - lines["U1"][0][i]) / lines["U1"][1][i] for i, k in enumerate(keys)]), lines=lines
        )
    elif stage == "plants":
        keys, arr = load("C1")
        lines = fitted(keys, arr=arr)
        mu, sd = lines["U1"][:2]
        flat = np.array([r for w in english() for r in w])
        rng = np.random.default_rng(514)
        kinds = [*KEYS, *AFTER]
        hits = np.zeros((len(kinds), len(keys)), dtype=int)
        with ProcessPoolExecutor(max_workers=12) as pool:
            texts = [
                (kinds[k], plant(kinds[k], flat, mix, rng, shape)) for k in range(len(kinds)) for _ in range(PLANTS)
            ]
            rows = list(pool.map(fn_mix, [(t, mix, shape) for _, t in texts], chunksize=4))
        for (kind, _), r in zip(texts, rows, strict=True):
            z = (np.array([r[k] for k in keys]) - mu) / sd
            for part in PARTS:
                at, line = lines[part][3], lines[part][2]
                hits[kinds.index(kind)] += (np.abs(z) > line) * at
        for k, kind in enumerate(kinds):
            top = np.argsort(-hits[k])[:4]
            print(f"{kind}: " + "; ".join(f"{keys[i]} {hits[k, i]}" for i in top if hits[k, i]), flush=True)
        reach = hits.max(axis=0)
        print("void, under 7 of 10 on every kind:", [k for k, v in zip(keys, reach, strict=True) if v < 7], flush=True)
    elif stage == "real":
        keys, arr = null_rows(c, lay=lay, n=NULLS, seed=800, fn=fn)
        save("real", keys, arr)
        lines = fitted(keys, arr=arr)
        o = fn(c=c, lay=lay)
        report(
            keys, z=np.array([(o[k] - lines["U1"][0][i]) / lines["U1"][1][i] for i, k in enumerate(keys)]), lines=lines
        )
    elif stage == "extend":
        keys, arr = load("real")
        more = null_rows(c, lay=lay, n=EXTENDED, seed=900, fn=fn)[1]
        save("real_extended", keys, more)
        lines = fitted(keys, arr=np.r_[arr, more])
        o = fn(c=c, lay=lay)
        report(
            keys, z=np.array([(o[k] - lines["U1"][0][i]) / lines["U1"][1][i] for i, k in enumerate(keys)]), lines=lines
        )
    elif stage == "follow":
        keys, arr = load("real_extended") if (OUT / "real_extended.npz").exists() else load("real")
        lines = fitted(keys, arr=arr)
        o = fn(c=c, lay=lay)
        z = np.array([(o[k] - lines["U1"][0][i]) / lines["U1"][1][i] for i, k in enumerate(keys)])
        hits = report(keys, z=z, lines=lines)
        if not hits:
            return
        ekeys, earr = null_rows(c, lay=lay, n=NULLS, seed=1000, fn=fn, euler=True)
        half = len(earr) // 2
        mu, sd = earr[:half].mean(axis=0), earr[:half].std(axis=0, ddof=1)
        for k in hits:
            i = ekeys.index(k)
            print(f"bigram-exact shuffles: {k} z {(o[k] - mu[i]) / sd[i] if sd[i] > 0 else 0.0:+.2f}", flush=True)
        pos = np.concatenate([np.arange((lay.seg == s).sum()) / (lay.seg == s).sum() for s in np.unique(lay.seg)])
        for name, mask in (("first half", pos < 0.5), ("second half", pos >= 0.5)):
            sub = s1.Layout(*(getattr(lay, f)[mask] for f in s1.Layout.__slots__))
            hkeys, harr = null_rows(c[mask], lay=sub, n=NULLS // 2, seed=7000, fn=fn)
            half = len(harr) // 2
            mu, sd = harr[:half].mean(axis=0), harr[:half].std(axis=0, ddof=1)
            ho = fn(c=c[mask], lay=sub)
            for k in hits:
                i = hkeys.index(k)
                print(f"replication {name}: {k} z {(ho[k] - mu[i]) / sd[i]:+.2f}", flush=True)
    else:
        raise SystemExit(f"unknown stage {stage}")


def s1_fn(shape: dict[str, np.ndarray]):
    """Return the statistics function bound to the shape table."""
    return functools.partial(stats_all, shape=shape)


def fn_mix(args: tuple) -> dict[str, float]:
    """Return the statistics of one mixed text."""
    t, lay, shape = args
    return stats_all(t, lay, shape)


if __name__ == "__main__":
    main()
