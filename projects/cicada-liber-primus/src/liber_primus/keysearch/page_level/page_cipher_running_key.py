"""Roadmap #006.5: another page's ciphertext as running key. If c_A = p ± c_B, then c_A ∓ c_B is plaintext and its IoC
is English-like. Every pair of unsolved pages is scanned at every alignment with 150-rune windows; a window counts
if its IoC exceeds the maximum over 100 shuffled page pairs; the same scan on shuffled pairs is the background.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.page_cipher_running_key
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

WIN = 150
NULL_PAIRS = 100


def pages() -> list[np.ndarray]:
    """Return the rune arrays of the unsolved pages that have at least one window of runes."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for si, seg in enumerate(body.split("$")[:-1]):
        if si in lp.UNSOLVED:
            for pg in seg.split("%"):
                runes = np.array([lp.IDX[c] for c in pg if c in lp.IDX])
                if len(runes) >= WIN:
                    out.append(runes)
    return out


def window_ioc(d: np.ndarray) -> np.ndarray:
    """Return the IoC × 29 of every WIN-rune window of d (sliding by one)."""
    oh = np.zeros((len(d), lp.N))
    oh[np.arange(len(d)), d] = 1
    cs = np.vstack([np.zeros(lp.N), np.cumsum(oh, axis=0)])
    counts = cs[WIN:] - cs[:-WIN]
    return (counts * (counts - 1)).sum(axis=1) / (WIN * (WIN - 1)) * lp.N


def pair_max(a: np.ndarray, *, b: np.ndarray) -> tuple[float, int, str]:
    """Return the best window IoC, offset and sign of one page minus or plus another."""
    best = (0.0, 0, "")
    for o in range(-(len(b) - WIN), len(a) - WIN + 1):
        ai, bi = max(o, 0), max(-o, 0)
        n = min(len(a) - ai, len(b) - bi)
        if n < WIN:
            continue
        for op, d in (("-", (a[ai : ai + n] - b[bi : bi + n]) % lp.N), ("+", (a[ai : ai + n] + b[bi : bi + n]) % lp.N)):
            m = float(window_ioc(d=d).max())
            if m > best[0]:
                best = (m, o, op)
    return best


def scan(pg: list[np.ndarray]) -> list[tuple[float, int, int, int, str]]:
    """Return the best alignment of every unordered pair of pages."""
    out = []
    for i, a in enumerate(pg):
        for j in range(i + 1, len(pg)):
            m, o, op = pair_max(a=a, b=pg[j])
            out.append((m, i, j, o, op))
    return out


def main() -> None:
    """Set the shuffled-pair threshold, run a drifting control, then scan all pairs and report."""
    rng = np.random.default_rng(3301)
    pg = pages()
    print(f"python {sys.version.split()[0]}; unsolved pages with ≥ {WIN} runes: {len(pg)}; window {WIN}")
    null = []
    for _ in range(NULL_PAIRS):
        i, j = rng.choice(len(pg), size=2, replace=False)
        null.append(pair_max(a=rng.permutation(pg[i]), b=rng.permutation(pg[j]))[0])
    thr = max(null)
    print(f"threshold: max window IoC over {NULL_PAIRS} shuffled page pairs = {thr:.3f}")

    plain = [r for ws in lp.plain_segments() for w in ws for r in w]
    key = pg[0]
    p = np.array(plain[: len(key) - 1])
    ctrl_a = np.r_[(p[:60] + key[:60]) % lp.N, (p[60:] + key[61 : len(p) + 1]) % lp.N]  # one skip drifts the key
    ctrl = pair_max(a=ctrl_a, b=key)
    print(f"control: solved English + page 0 with one skip → max window IoC {ctrl[0]:.3f}; exceeds: {ctrl[0] > thr}")

    rows = sorted(scan(pg=pg), reverse=True)
    over = [r for r in rows if r[0] > thr]
    print(f"real: {len(rows)} unordered pairs (both orders covered by ± and offsets); max {rows[0][0]:.3f}")
    print(f"   pairs with a window over the threshold: {len(over)}")
    for r in rows[:5]:
        print(f"   IoC {r[0]:.3f} pages {r[1]} and {r[2]} offset {r[3]} op {r[4]}")
    bg = sorted(scan(pg=[rng.permutation(x) for x in pg]), reverse=True)
    print(
        f"background (every page shuffled, same scan): max {bg[0][0]:.3f}; pairs over the threshold {sum(r[0] > thr for r in bg)}"
    )


if __name__ == "__main__":
    main()
