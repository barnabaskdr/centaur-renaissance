"""Round #548: #000's page-head confirmation under XOR on 5-bit letter codes. Over within-segment page pairs, runes
0-49, the LLR of English T(p1) xor T(p2) against independent runes on the non-zero aligned values, for code tables T
(ITA2, ASCII & 31, the rune index); null: page y shifted by 1-60. Stages: power (solved English only), real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.xor_page_head_depth
"""

import os
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.page_level.page_restart_depth import HEAD, pages
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, SHIFTS, SIMS = 29, 60, 2000
LATIN = [
    "F",
    "U",
    "TH",
    "O",
    "R",
    "C",
    "G",
    "W",
    "H",
    "N",
    "I",
    "J",
    "EO",
    "P",
    "X",
    "S",
    "T",
    "B",
    "E",
    "M",
    "L",
    "NG",
    "OE",
    "D",
    "A",
    "AE",
    "Y",
    "IA",
    "EA",
]
ITA2 = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        (3, 25, 14, 9, 1, 13, 26, 20, 6, 11, 15, 18, 28, 12, 24, 22, 23, 10, 5, 16, 7, 30, 19, 29, 21, 17),
        strict=True,
    )
)
ASCII = {ch: ord(ch) & 31 for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
# The seven digraph runes take the four letters with no rune, then spare codes in ascending order.
SPARE = "KQVZ"


def table(letters: dict[str, int], spare_codes: tuple[int, ...]) -> np.ndarray:
    """Return the 5-bit code of each rune, giving digraph runes the spare codes."""
    spares = [letters[ch] for ch in SPARE] + list(spare_codes)
    digraphs = iter(spares)
    return np.array([letters[r] if len(r) == 1 else next(digraphs) for r in LATIN])


TABLES = {
    "ITA2": table(ITA2, (0, 2, 4)),
    "ASCII & 31": table(ASCII, (0, 27, 28)),
    "rune index": np.arange(N),
}


def llr_table(t: np.ndarray, *, u: np.ndarray) -> np.ndarray:
    """Return the log-likelihood ratio of each non-zero XOR value, English against independent runes."""
    eng, ind = np.zeros(32), np.zeros(32)
    for a in range(N):
        for b in range(N):
            eng[t[a] ^ t[b]] += u[a] * u[b]
            ind[t[a] ^ t[b]] += 1
    eng[0] = ind[0] = 0
    with np.errstate(divide="ignore", invalid="ignore"):  # values no rune pair yields are never indexed
        return np.log((eng / eng.sum()) / (ind / ind.sum()))


def power(t: np.ndarray, u: np.ndarray, llr: np.ndarray, rng: np.random.Generator) -> float:
    """Return the share of simulated quarter-in-depth page sets beating the null's 95th percentile."""
    n, stats = 215 * HEAD, {}
    for f in (0.0, 0.25):
        out = []
        for _ in range(SIMS):
            depth = rng.random(n) < f
            p1, p2 = rng.choice(N, size=n, p=u), rng.choice(N, size=n, p=u)
            c1, c2 = rng.integers(N, size=n), rng.integers(N, size=n)
            x = np.where(depth, t[p1] ^ t[p2], t[c1] ^ t[c2])
            out.append(float(llr[x[x != 0]].sum()))
        stats[f] = np.array(out)
    return float(np.mean(stats[0.25] > np.percentile(stats[0.0], 95)))


def stat(t: np.ndarray, llr: np.ndarray, pairs: list[tuple], s: int) -> float:
    """As page_head_excess_confirmation.py: both orders when shifted, one when aligned; per 10,000 non-zero values."""
    total, n = 0.0, 0
    for x, y in pairs:
        for a, b in ((x, y), (y, x)) if s else ((x, y),):
            if len(b) >= HEAD + s:
                d = t[np.asarray(a[:HEAD])] ^ t[np.asarray(b[s : s + HEAD])]
                d = d[d != 0]
                total += float(llr[d].sum())
                n += len(d)
    return total / n * 10000


def main() -> None:
    """Report each code table's power and, at the real stage, its LLR against the shifted null."""
    stage = os.environ["STAGE"]
    flat = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    u = np.bincount(flat, minlength=N) / len(flat)
    rng = np.random.default_rng(548)
    llrs = {name: llr_table(t, u=u) for name, t in TABLES.items()}
    for name, t in TABLES.items():
        if len(set(t.tolist())) != N:
            raise ValueError(f"{name} is not injective on the runes")
        print(f"{name}: power at a quarter in depth {power(t, u, llrs[name], rng):.3f}", flush=True)
    if stage != "real":
        return
    rules_clean("548")
    pairs = [(x, y) for (a, x), (b, y) in combinations(pages(), 2) if a == b]
    for name, t in TABLES.items():
        obs = stat(t, llrs[name], pairs, 0)
        null = np.array([stat(t, llrs[name], pairs, s) for s in range(1, SHIFTS + 1)])
        rank = int(np.sum(null >= obs)) + 1
        print(f"{name}: aligned {obs:+.2f}; shifted mean {null.mean():+.2f}, max {null.max():+.2f}; rank {rank} of 61")


if __name__ == "__main__":
    main()
