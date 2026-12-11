"""Round #601: Conway's Life, Rule 110 and Mandelbrot escape times as key streams. Each stream's expected cipher IoC,
the solved rune shares convolved with its residue shares, kills it outside the uniform-key band; the rest go through
#304's prefilter and skip beam over offsets to 4,999, on the eight heads and their permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.life_rule_mandelbrot
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import primorial_keystream as r304

LENGTH = r304.OFFSETS + r304.NEED
GENS = 6000
BAND = (0.9989, 1.0013)
PAGES = lp.RAW / "iddqd" / "liber-primus__images--full"
LIFE = {
    "glider": ["010", "001", "111"],
    "R-pentomino": ["011", "110", "010"],
    "acorn": ["0100000", "0001000", "1100111"],
    "diehard": ["00000010", "11000000", "01000111"],
    "LWSS": ["01001", "10000", "10001", "11110"],
    "Gosper gun": [
        "000000000000000000000000100000000000",
        "000000000000000000000010100000000000",
        "000000000000110000001100000000000011",
        "000000000001000100001100000000000011",
        "110000000010000010001100000000000000",
        "110000000010001011000010100000000000",
        "000000000010000010000000100000000000",
        "000000000001000100000000000000000000",
        "000000000000110000000000000000000000",
    ],
}


def life_seeds() -> dict[str, np.ndarray]:
    """Return the named patterns and each page JPEG at 128 x 128, ink below its mean brightness, as 0/1 grids."""
    out = {name: np.array([[int(c) for c in row] for row in rows], dtype=np.uint8) for name, rows in LIFE.items()}
    for p in sorted(PAGES.glob("*.jpg")):
        g = np.asarray(Image.open(p).convert("L").resize((128, 128)), dtype=np.float64)
        out[f"page {p.stem}"] = (g < g.mean()).astype(np.uint8)
    return out


def life_streams(item: tuple[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the key streams read from a Life run grown from one seed pattern."""
    name, seed = item
    n = 256
    g = np.zeros((n, n), dtype=np.uint8)
    r0, c0 = (n - seed.shape[0]) // 2, (n - seed.shape[1]) // 2
    g[r0 : r0 + seed.shape[0], c0 : c0 + seed.shape[1]] = seed
    pop, births, win = [], [], []
    for _ in range(GENS + 1):
        pop.append(int(g.sum()))
        win.append(int("".join(map(str, g[n // 2, n // 2 : n // 2 + 5])), 2))
        nb = sum(np.roll(np.roll(g, dr, 0), dc, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0))
        new = ((nb == 3) | ((g == 1) & (nb == 2))).astype(np.uint8)
        births.append(int(((new == 1) & (g == 0)).sum()))
        g = new
    p, w = np.array(pop), np.array(win)
    return {
        f"life {name} population": p % lp.N,
        f"life {name} population change": np.diff(p) % lp.N,
        f"life {name} births": np.array(births) % lp.N,
        f"life {name} window mod": w % lp.N,
        f"life {name} window reject": w[w < lp.N],
    }


def rule110_streams(item: tuple[str, str]) -> dict[str, np.ndarray]:
    """Return the key streams read from a Rule 110 run grown from one seed bit string."""
    name, bits = item
    width, gens = 65536, 8 * GENS
    row = np.zeros(width, dtype=np.uint8)
    at = width - 100 - len(bits)
    row[at : at + len(bits)] = [int(b) for b in bits]
    centre = at + len(bits) - 1
    cols, pop, win = {d: [] for d in (1, 10, 100)}, [], []
    table = np.array([0, 1, 1, 1, 0, 1, 1, 0], dtype=np.uint8)  # neighbourhood 4l + 2c + r -> Rule 110's bit
    for _ in range(gens + 1):
        for d, col in cols.items():
            col.append(int(row[centre - d]))
        pop.append(int(row.sum()))
        win.append(int("".join(map(str, row[centre - 4 : centre + 1])), 2))
        row = table[4 * np.roll(row, 1) + 2 * row + np.roll(row, -1)]
    out = {}
    for d, col in cols.items():
        groups = np.array([int("".join(map(str, col[i : i + 5])), 2) for i in range(0, len(col) - 4, 5)])
        out[f"rule 110 {name} column {d} mod"] = groups % lp.N
        out[f"rule 110 {name} column {d} reject"] = groups[groups < lp.N]
    p, w = np.array(pop), np.array(win)
    return out | {
        f"rule 110 {name} population": p % lp.N,
        f"rule 110 {name} population change": np.diff(p) % lp.N,
        f"rule 110 {name} window mod": w % lp.N,
        f"rule 110 {name} window reject": w[w < lp.N],
    }


def escape(z0: np.ndarray, cap: int) -> np.ndarray:
    """Return each point's Mandelbrot escape count (|z| > 2), cap for points that never escape."""
    z, out = np.zeros_like(z0), np.full(z0.shape, cap)
    alive = np.ones(z0.shape, dtype=bool)
    for i in range(cap):
        z[alive] = z[alive] ** 2 + z0[alive]
        gone = alive & (np.abs(z) > 2)
        out[gone], alive = i, alive & ~gone
    return out


def mandelbrot_streams() -> dict[str, np.ndarray]:
    """Return the key streams of Mandelbrot escape times along the named paths."""
    t = np.linspace(0, 1, LENGTH)
    theta = t * 40 * np.pi
    paths = {
        "row y 0": -2.5 + 3.5 * t + 0j,
        "row y 0.1": -2.5 + 3.5 * t + 0.1j,
        "row y 0.5": -2.5 + 3.5 * t + 0.5j,
        "spiral": -0.75 + 1.5 * t * np.exp(1j * theta),
    }
    return {
        f"mandelbrot {p} cap {cap}": escape(z0, cap) % lp.N for p, z0 in paths.items() for cap in (29, 100, 256, 1000)
    }


def expected_ioc(k: np.ndarray, *, sol: np.ndarray) -> float:
    """Return 29 times the sum of squared cipher shares when plaintext at the solved shares meets k's residues."""
    q = np.bincount(k[:LENGTH] % lp.N, minlength=lp.N) / max(len(k[:LENGTH]), 1)
    c = np.array([sum(sol[p] * q[(j - p) % lp.N] for p in range(lp.N)) for j in range(lp.N)])
    return float(lp.N * c @ c)


def _plant(item: tuple[str, np.ndarray, int]) -> float:
    name, k, off = item
    plant = k1.encipher(plain=r304.PLAIN[3][: d2.HEAD], k=k[off:], off=0)
    res = r304.search(c=plant, keys={name: k}, model=r304.HELD)
    return max(v[0] for v in res.values())


def main() -> None:
    """Filter the streams by expected cipher IoC, then search the survivors on the heads and copies."""
    t = time.time()
    seeds = life_seeds()
    rule = {"one cell": "1", "3301": format(3301, "b"), "1033": format(1033, "b")}
    with ProcessPoolExecutor(max_workers=10) as pool:
        keys = {k: v for part in pool.map(life_streams, seeds.items()) for k, v in part.items()}
        keys |= {k: v for part in pool.map(rule110_streams, rule.items()) for k, v in part.items()}
    keys |= mandelbrot_streams()
    sol = np.bincount(np.concatenate([np.array(x) for x in r304.PLAIN]), minlength=lp.N) / sum(map(len, r304.PLAIN))
    short = sorted(n for n, k in keys.items() if len(k) < LENGTH)
    ioc = {n: expected_ioc(k=k, sol=sol) for n, k in keys.items() if len(k)}
    alive = sorted(n for n, v in ioc.items() if BAND[0] <= v <= BAND[1] and n not in short)
    print(
        f"python {sys.version.split()[0]}; life seeds {len(seeds)}; streams {len(keys)}; short {len(short)}", flush=True
    )
    for fam in ("life", "rule 110", "mandelbrot"):
        vs = [v for n, v in ioc.items() if n.startswith(fam)]
        inside = [n for n in alive if n.startswith(fam)]
        print(f"{fam}: streams {len(vs)}; expected IoC {min(vs):.4f} to {max(vs):.4f}; inside band {len(inside)}")
    for n in alive:
        print(f"   inside: {n} {ioc[n]:.4f}")
    print(f"short (fewer than {LENGTH} values): {[(n, len(keys[n]), round(ioc.get(n, 0.0), 4)) for n in short]}")
    if not alive:
        print(f"finished in {time.time() - t:.0f} s")
        return
    keys = {n: keys[n][:LENGTH].astype(np.int64) for n in alive}
    rng = np.random.default_rng(601)
    plants = [(n, keys[n], int(rng.integers(0, r304.OFFSETS))) for n in rng.choice(alive, 10, replace=len(alive) < 10)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        ctrls = list(pool.map(_plant, plants))
        print(f"controls {[round(c, 3) for c in ctrls]}; found {sum(c >= d2.HIT for c in ctrls)} of 10", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        chunks = [{n: keys[n] for n in alive[j::20]} for j in range(min(20, len(alive)))]
        jobs = [(i, c, cn, ch) for i, c, cn in d2.CIPHERS for ch in chunks]
        rows = [r for part in pool.map(r304._work, jobs) for r in part]
    k1.report(label=f"#601 automaton and escape-time keys inside the band ({len(rows)} stream-sign-heads)", rows=rows,
              ctrl=max(ctrls))  # fmt: skip
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
