"""Round #516's P4: one key sheet read forward on some pages and flipped on others. Summed coincidences between each
page and every other page's transformed grid, alignment fixed per transform, under #513's within-page shuffle with
one maximum per replicate. Plants use a shared sheet and skip 0.81. Stages: controls, plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.key_sheet_reuse
"""

import os

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.grid_and_geometry.equal_runes_by_place import skipped
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

N, REPS, WIDTH = lp.N, 10000, 80
TRANSFORMS = ("rows", "lines", "half turn")
PLANTS = 10


def grid(lay: s1.Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return each rune's line and column on its page, the line's length and the page's line count."""
    line = np.zeros(len(lay.page), int)
    col = np.zeros(len(lay.page), int)
    for g in np.unique(lay.page):
        idx = np.flatnonzero(lay.page == g)
        line[idx] = np.cumsum(lay.line_start[idx]) - 1
        for k in np.unique(line[idx]):
            row = idx[line[idx] == k]
            col[row] = np.arange(len(row))
    length = np.zeros(len(col), int)
    lines = np.zeros(len(col), int)
    for g in np.unique(lay.page):
        idx = np.flatnonzero(lay.page == g)
        lines[idx] = line[idx].max() + 1
        for k in np.unique(line[idx]):
            row = idx[line[idx] == k]
            length[row] = len(row)
    return line, col, length, lines


def places(lay: s1.Layout) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return each rune place on the grid and under its flipped transforms."""
    line, col, length, lines = grid(lay)
    size = WIDTH
    return line * size + col, {
        "rows": line * size + (length - 1 - col),
        "lines": (lines - 1 - line) * size + col,
        "half turn": (lines - 1 - line) * size + (length - 1 - col),
    }


def self_pairs(page: np.ndarray, *, f: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position pairs on one page that share a place under a transform, removed from the sum."""
    a, c = [], []
    for g in np.unique(page):
        idx = np.flatnonzero(page == g)
        at = {int(p): int(i) for p, i in zip(f[idx], idx, strict=True)}
        for i in idx:
            j = at.get(int(t[i]))
            if j is not None:
                a.append(j)
                c.append(int(i))
    return np.array(a, int), np.array(c, int)


def summed(q: np.ndarray, *, f: np.ndarray, t: np.ndarray, pairs: tuple[np.ndarray, np.ndarray], size: int) -> int:
    """Return the summed coincidences between a page and a transformed grid, excluding self pairs."""
    x = np.bincount(f * N + q, minlength=size)
    y = np.bincount(t * N + q, minlength=size)
    return int((x * y).sum() - (q[pairs[0]] == q[pairs[1]]).sum())


def scoped(page: np.ndarray, *, scopes: dict[str, np.ndarray], f: np.ndarray, tr: dict[str, np.ndarray]) -> dict:
    """Build the per-scope tests of pages against every transform."""
    tests = {}
    size = int(max(f.max(), *(t.max() for t in tr.values())) + 1) * N
    for name, mask in scopes.items():
        for k, t in tr.items():
            tests[f"{name} {k}"] = (mask, f[mask], t[mask], self_pairs(page[mask], f=f[mask], t=t[mask]))
    return {"tests": tests, "size": size}


def table(c: np.ndarray, page: np.ndarray, plan: dict, rng: np.random.Generator, reps: int) -> dict:
    """Return the real and within-page shuffled coincidence tables."""
    keys = list(plan["tests"])

    def row(q: np.ndarray) -> list[int]:
        return [summed(q[m], f=f, t=t, pairs=p, size=plan["size"]) for m, f, t, p in plan["tests"].values()]

    real = np.array(row(c), float)
    null = np.zeros((reps, len(keys)))
    for r in range(reps):
        q = c[np.lexsort((rng.random(len(c)), page))][np.argsort(np.argsort(page, kind="stable"))]
        null[r] = row(q)
    mu, sd = null.mean(axis=0), null.std(axis=0)
    zs, top = (real - mu) / sd, ((null - mu) / sd).max(axis=1)
    return {"z": dict(zip(keys, zs.round(2).tolist(), strict=True)), "max": float(zs.max()), "top": top}


def plant(plain: np.ndarray, lay: s1.Layout, k: str, rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    """Encipher line by line from one sheet; half the pages read it under transform k, and a skip shifts that line."""
    line, _, length, lines = grid(lay)
    sheet = rng.integers(N, size=(64, WIDTH))
    pick = dict(zip(np.unique(lay.page).tolist(), rng.random(len(np.unique(lay.page))) < 0.5, strict=True))
    out = plain.copy()
    for g in np.unique(lay.page[mask]):
        idx = np.flatnonzero(lay.page == g)
        for li in np.unique(line[idx]):
            row = idx[line[idx] == li]
            turned = pick[int(g)]
            s = lines[row[0]] - 1 - li if turned and k != "rows" else li
            w = np.arange(WIDTH)
            if turned and k != "lines":
                w = (length[row[0]] - 1 - w) % WIDTH
            out[row] = skipped(plain[row], sheet[s][w])
    return out


def setup() -> tuple[np.ndarray, s1.Layout, dict[str, np.ndarray], dict]:
    """Return the unsolved stream, its layout, the scopes and the test plan."""
    c, lay = s1.unsolved()
    f, tr = places(lay)
    image = lay.page + 2
    scopes = {"whole": np.ones(len(c), bool), "vines": (image >= 57) & (image <= 72)}
    return c, lay, scopes, scoped(lay.page, scopes=scopes, f=f, tr=tr)


def main() -> None:
    """Run the STAGE env stage: controls, plants or real."""
    rng = np.random.default_rng(5160)
    stage = os.environ["STAGE"]
    c, lay, scopes, plan = setup()
    ctl = s1.english_controls(lay)
    bar_null = None
    if stage == "real":
        b.rules_clean()
        got = table(c, lay.page, plan, rng, REPS)
    else:
        got = table(ctl["C1 uniform key, skip"], lay.page, plan, rng, REPS if stage == "controls" else 2000)
    bar_null = float(np.quantile(got["top"], 1 - b.ALPHA / b.GROUPS))
    print(f"{stage}: z {got['z']}, max {got['max']:.2f}, bar {bar_null:.2f}", flush=True)
    if stage != "plants":
        return
    plain = ctl["C3 substitution"]
    for scope, mask in scopes.items():
        for k in TRANSFORMS:
            hits = 0
            for _ in range(PLANTS):
                q = plant(plain, lay, k, rng, mask)
                g = table(q, lay.page, plan, rng, 200)
                hits += g["z"][f"{scope} {k}"] >= bar_null
                print(f"  {scope} {k}: z {g['z'][f'{scope} {k}']:.2f}", flush=True)
            print(f"P4 plant {scope} {k}: {hits}/{PLANTS}, needs 7", flush=True)


if __name__ == "__main__":
    main()
