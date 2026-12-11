"""Round #246: a key from the page grid. Coincidence rates of vertical differences c[r, j] - c[r-1, j], within lines
and within page columns, pooled over the unsolved pages, against 200 within-page shuffles; segment 4's plaintext
planted into the first pages' layout under each construction as the control.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.page_grid_differences
"""

import itertools
import sys

import numpy as np

from liber_primus.core import gematria as lp

NULLS, LINE = 200, 2.71
PLAIN4 = [r for w in lp.plain_segments()[3] for r in w]


def pages() -> list[list[np.ndarray]]:
    """Read the unsolved pages as lists of lines of rune indices."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    segs = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    out = []
    for i in lp.UNSOLVED:
        for page in segs[i].split("%"):
            lines = [np.array([lp.IDX[c] for c in ln if c in lp.IDX], dtype=np.int64) for ln in page.split("/")]
            lines = [ln for ln in lines if len(ln)]
            if len(lines) >= 2:
                out.append(lines)
    return out


def _pairs(groups: list[np.ndarray]) -> tuple[int, int]:
    same = total = 0
    for g in groups:
        n = np.bincount(g, minlength=lp.N)
        same += int((n * (n - 1)).sum())
        total += len(g) * (len(g) - 1)
    return same, total


def stats(pg: list[list[np.ndarray]]) -> dict[str, float]:
    """Return the coincidence rates of vertical differences within lines and within page columns."""
    vert, rows, cols = [], [], []
    for lines in pg:
        rows += lines
        width = max(map(len, lines))
        cols += [np.array([ln[j] for ln in lines if j < len(ln)]) for j in range(width)]
        for a, b in itertools.pairwise(lines):
            m = min(len(a), len(b))
            vert.append((b[:m] - a[:m]) % lp.N)
    v = np.concatenate(vert)
    n = np.bincount(v, minlength=lp.N)
    out = {"V": float((n * (n - 1)).sum() / (len(v) * (len(v) - 1)))}
    for name, groups in (("R", rows), ("C", cols)):
        s, t = _pairs(groups)
        out[name] = s / t
    return out


def shuffle(pg: list[list[np.ndarray]], rng: np.random.Generator) -> list[list[np.ndarray]]:
    """Shuffle the runes of each page and cut them back into the original line lengths."""
    out = []
    for lines in pg:
        flat = rng.permutation(np.concatenate(lines))
        cut = np.cumsum([len(ln) for ln in lines])[:-1]
        out.append(np.split(flat, cut))
    return out


def plant(pg: list[list[np.ndarray]], form: str, rng: np.random.Generator) -> list[list[np.ndarray]]:
    """Lay segment 4 plaintext into the page layout under one construction of the grid key."""
    out, pos = [], 0
    for lines in pg:
        if pos >= len(PLAIN4):
            out.append(lines)
            continue
        new, prev = [], None
        col = rng.integers(0, lp.N, size=max(map(len, lines)))
        for ln in lines:
            p = np.array(PLAIN4[pos : pos + len(ln)], dtype=np.int64)
            pos += len(p)
            if len(p) < len(ln):
                new.append(np.concatenate([p, ln[len(p) :]]) if form != "V" else ln)
                prev = ln
                continue
            if form == "V":
                c = ln.copy() if prev is None else (p + np.resize(prev, len(p))) % lp.N
            elif form == "R":
                c = (p + int(rng.integers(lp.N))) % lp.N
            else:
                c = (p + col[: len(p)]) % lp.N
            new.append(c)
            prev = c
        out.append(new)
    return out


def main() -> None:
    """Compare the real grid statistics with 200 within-page shuffles and the plants."""
    rng = np.random.default_rng(246)
    pg = pages()
    real = stats(pg=pg)
    nulls = [stats(pg=shuffle(pg=pg, rng=rng)) for _ in range(NULLS)]
    mu = {k: np.mean([x[k] for x in nulls]) for k in real}
    sd = {k: np.std([x[k] for x in nulls]) for k in real}
    z = {k: (real[k] - mu[k]) / sd[k] for k in real}
    print(f"python {sys.version.split()[0]}; pages {len(pg)}; lines {sum(map(len, pg))}; plant runes {len(PLAIN4)}")
    passed = {}
    for form in ("V", "R", "C"):
        zc = (stats(pg=plant(pg=pg, form=form, rng=rng))[form] - mu[form]) / sd[form]
        passed[form] = zc > LINE
        print(f"   control {form}: z {zc:+.2f}; passes {passed[form]}")
    for k in real:
        print(
            f"{k}: real {real[k]:.5f}, null mean {mu[k]:.5f} sd {sd[k]:.5f}, z {z[k]:+.2f}; past the line {z[k] > LINE}"
        )


if __name__ == "__main__":
    main()
