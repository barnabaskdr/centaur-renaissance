"""Round #516: does the book's art, layout, file structure and text line up page by page? P1 boundaries, P2 a screen
that claims nothing, P3 mirror symmetry; rules in docs/rounds/516.md. STAGE=real exits unless that file is committed and
clean. Stages: controls, plants, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.page_alignment_battery
"""

import csv
import os
import subprocess
import sys

import numpy as np
from scipy import stats

from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

OUT = lp.RESULTS / "r516"
REPS, ALPHA, GROUPS = 20000, 0.005, 3
TEXT = ("ioc", "doublets", "word_len", "gematria")
MIRROR = ("ioc", "doublets", "word_len", "gematria", "stops_rate", "bytes")
BLOCKS = {
    "art": ("figures", "ink", "initials"),
    "marks": ("stops_rate", "clusters"),
    "files": ("bytes", "outguess"),
    "text": TEXT,
}
GEMATRIA = np.array(lp.primes(lp.N))


def read(name: str) -> dict[int, dict]:
    """Return the rows of a page table keyed by image number."""
    return {int(r["image"]): r for r in csv.DictReader(open(OUT / name))}


def join(solved_only: bool) -> list[dict]:
    """Merge the tables by image; the rules gate lives in main, and solved_only keeps controls off unsolved pages."""
    art, text = read("pages_art.csv"), read("pages_text.csv")
    rows = [art[i] | text[i] for i in sorted(text) if not solved_only or text[i]["solved"] == "1"]
    for r in rows:
        r["stops_rate"] = int(r["stops"]) / int(r["runes"])
    return rows


def residual(rows: list[dict], *, names: tuple[str, ...]) -> np.ndarray:
    """Standardise each column after regressing it on log runes, so page length carries no signal."""
    x = np.log([float(r["runes"]) for r in rows])
    out = []
    for k in names:
        y = np.array([float(r[k] or 0) for r in rows])
        if y.std() == 0:
            raise SystemExit(f"constant column {k}")
        e = y - np.polyval(np.polyfit(x, y, 1), x)
        out.append((e - e.mean()) / e.std())
    return np.array(out).T


def change(z: np.ndarray, at: np.ndarray) -> float:
    """Return the mean change of the residuals across the given boundaries."""
    return float(np.abs(z[at] - z[at - 1]).sum(axis=1).mean())


def boundary_test(z: np.ndarray, *, sets: dict[str, np.ndarray], rng: np.random.Generator, reps: int) -> dict:
    """Standardised change at each boundary set against random sets of equal size; one maximum per replicate."""
    n = len(z)
    null = np.zeros((reps, len(sets)))
    for j, b in enumerate(sets.values()):
        null[:, j] = [change(z, rng.permutation(np.arange(1, n))[: len(b)]) for _ in range(reps)]
    mu, sd = null.mean(axis=0), null.std(axis=0)
    real = np.array([change(z, b) for b in sets.values()])
    zs, top = (real - mu) / sd, ((null - mu) / sd).max(axis=1)
    return {
        "z": dict(zip(sets, zs.round(2).tolist(), strict=True)),
        "p": dict(zip(sets, ((null >= real).sum(axis=0) + 1) / (reps + 1), strict=True)),
        "max": float(zs.max()),
        "bar": float(np.quantile(top, 1 - ALPHA / GROUPS)),
    }


def mirror_value(z: np.ndarray, *, spans: list[np.ndarray]) -> float:
    """Mean product of a page with its mirror across each span, summed over columns; the middle page is left out."""
    a = np.concatenate([s[: len(s) // 2] for s in spans])
    b = np.concatenate([s[::-1][: len(s) // 2] for s in spans])
    return float((z[a] * z[b]).mean(axis=0).sum())


def mirror_test(z: np.ndarray, *, scopes: dict[str, list[np.ndarray]], rng: np.random.Generator, reps: int) -> dict:
    """Each column shifts on its own inside each span, which keeps its run structure and gives a usable tail."""
    real = np.array([mirror_value(z, spans=s) for s in scopes.values()])
    null = np.zeros((reps, len(scopes)))
    for r in range(reps):
        for j, spans in enumerate(scopes.values()):
            q = z.copy()
            for s in spans:
                for c in range(z.shape[1]):
                    q[s, c] = np.roll(z[s, c], rng.integers(len(s)))
            null[r, j] = mirror_value(q, spans=spans)
    mu, sd = null.mean(axis=0), null.std(axis=0)
    zs, top = np.abs(real - mu) / sd, (np.abs(null - mu) / sd).max(axis=1)
    return {
        "z": dict(zip(scopes, ((real - mu) / sd).round(2).tolist(), strict=True)),
        "max": float(zs.max()),
        "bar": float(np.quantile(top, 1 - ALPHA / GROUPS)),
    }


def effective(z: np.ndarray) -> float:
    """Li and Ji's effective number of tests from the columns' correlation eigenvalues."""
    w = np.abs(np.linalg.eigvalsh(np.atleast_2d(np.corrcoef(z.T))))
    return float(((w >= 1).astype(float) + (w - np.floor(w))).sum())


def screen(rows: list[dict]) -> list[tuple]:
    """Spearman between blocks after the length residual; a column non-zero on under 5 pages stays out."""
    blocks = {}
    for b, names in BLOCKS.items():
        kept = tuple(k for k in names if sum(float(r[k] or 0) != 0 for r in rows) >= 5)
        blocks[b] = (kept, residual(rows, names=kept))
    out, tests = [], 0.0
    names = list(blocks)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            tests += effective(blocks[a][1]) * effective(blocks[b][1])
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for j, ka in enumerate(blocks[a][0]):
                for m, kb in enumerate(blocks[b][0]):
                    r, p = stats.spearmanr(blocks[a][1][:, j], blocks[b][1][:, m])
                    out.append((float(p), float(r), ka, kb))
    print(f"screen: {len(out)} pairs, {tests:.1f} effective, level {0.05 / tests:.5f}", flush=True)
    return sorted(t for t in out if t[0] < 0.05 / tests)


def sets_of(rows: list[dict]) -> dict[str, np.ndarray]:
    """Boundaries as indices into rows: a value at i is the step from page i - 1 to page i."""
    seg = np.array([int(r["seg"]) for r in rows])
    sec = np.array([int(r["section"]) for r in rows])
    clu = np.array([int(r["clusters"]) > 0 for r in rows])
    starts = 1 + np.flatnonzero(seg[1:] != seg[:-1])
    art = 1 + np.flatnonzero(sec[1:] != sec[:-1])
    after = 1 + np.flatnonzero(clu[:-1])
    split = np.array([i for i, r in enumerate(rows) if int(r["image"]) == 33])
    return {
        "art": art,
        "segment": starts,
        "cluster": after,
        "independent": np.union1d(np.setdiff1d(after, starts), split),
    }


def page_columns(c: np.ndarray, *, ws: np.ndarray) -> dict:
    """Return the text facts of one page."""
    n = len(c)
    t = np.bincount(c, minlength=lp.N)
    return {
        "runes": n,
        "ioc": (t * (t - 1)).sum() * lp.N / (n * (n - 1)),
        "doublets": (c[1:] == c[:-1]).mean(),
        "word_len": n / max(1, ws.sum()),
        "gematria": GEMATRIA[c].mean(),
    }


def english_rows(rng: np.random.Generator, *, count: int) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Cut English to LP2's page sizes, sections drawn at random, each under a cipher with its own IoC."""
    _c, lay = s1.unsolved()
    pages = [np.flatnonzero(lay.page == g) for g in np.unique(lay.page)]
    ctl = s1.english_controls(lay)
    plain, ws = ctl["C3 substitution"], ctl["_ws"]
    flat = ctl["C1 uniform key, skip"]
    cuts = np.sort(rng.permutation(np.arange(1, len(pages)))[:count])
    sec = np.searchsorted(cuts, np.arange(len(pages)), side="right")
    out = []
    for i, idx in enumerate(pages):
        kind = sec[i] % 3
        key = rng.integers(lp.N, size=3)[np.arange(len(idx)) % 3]
        q = {0: plain[idx], 1: (plain[idx] + key) % lp.N, 2: flat[idx]}[kind]
        out.append(page_columns(q, ws=ws[idx]))
    return out, {"plant": cuts}


def stage_controls(rng: np.random.Generator) -> None:
    """Run the solved-page and English controls."""
    rows = join(True)
    print("solved rows:", [(r["image"], r["seg"]) for r in rows], flush=True)
    z = residual(rows, names=TEXT)
    seg = np.array([int(r["seg"]) for r in rows])
    print(
        "P1 solved method changes:",
        boundary_test(z, sets={"method": 1 + np.flatnonzero(seg[1:] != seg[:-1])}, rng=rng, reps=5000),
    )
    print(
        "P3 solved scope:",
        mirror_test(residual(rows, names=TEXT), scopes={"solved": [np.arange(len(rows))]}, rng=rng, reps=2000),
    )
    print("P2 solved flags:", screen(rows), flush=True)


def stage_plants(rng: np.random.Generator) -> None:
    """Run ten English plants through the boundary test."""
    hits = 0
    for t in range(10):
        rows, sets = english_rows(rng, count=9)
        z = residual(rows, names=TEXT)
        got = boundary_test(z, sets=sets, rng=rng, reps=2000)
        hits += got["max"] >= got["bar"]
        print(f"P1 plant {t}: z {got['max']:.2f} bar {got['bar']:.2f}", flush=True)
    print(f"P1 plants reached {hits}/10", flush=True)
    false = 0
    for _t in range(10):
        rows, _ = english_rows(rng, count=0)
        got = boundary_test(
            residual(rows, names=TEXT),
            sets={"none": np.sort(rng.permutation(np.arange(1, 55))[:9])},
            rng=rng,
            reps=2000,
        )
        false += got["max"] >= got["bar"]
    print(f"P1 false alarms on one-cipher English {false}/10", flush=True)
    n, flagged, names = 72, 0, sum(BLOCKS.values(), ())
    for _t in range(20):
        x = rng.normal(size=(n, len(names)))
        j = names.index("ioc")
        x[:, j] = 0.9 * x[:, 0] + np.sqrt(1 - 0.9**2) * x[:, j]
        rows = [dict(zip(names, v, strict=True)) | {"runes": 200 + i} for i, v in enumerate(x.tolist())]
        flagged += any({k, m} == {"figures", "ioc"} for _, _, k, m in screen(rows))
    print(f"P2 plants at r 0.9 reached {flagged}/20", flush=True)
    n, hits = 72, 0
    for _t in range(10):
        x = rng.normal(size=(n, 6))
        x[n // 2 :] = 0.5 * x[: n // 2][::-1] + np.sqrt(0.75) * x[n // 2 :]
        got = mirror_test((x - x.mean(0)) / x.std(0), scopes={"whole": [np.arange(n)]}, rng=rng, reps=1000)
        hits += got["max"] >= got["bar"]
    print(f"P3 plants at r 0.5 reached {hits}/10", flush=True)


def rules_clean(number: str = "516") -> None:
    """Check that the rules file is committed and clean."""
    path = lp.HERE / "docs" / "rounds" / f"{number}.md"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
    dirty = subprocess.run(["git", "status", "--porcelain", str(path)], capture_output=True, text=True).stdout.strip()
    if not tracked or dirty:
        raise SystemExit(f"docs/rounds/{number}.md must be committed and clean before STAGE=real")


def stage_real(rng: np.random.Generator) -> None:
    """Run the P1, P2 and P3 tests on the unsolved pages."""
    rules_clean()
    rows = join(False)
    un = [r for r in rows if r["solved"] == "0"]
    print("P1:", boundary_test(residual(un, names=TEXT), sets=sets_of(un), rng=rng, reps=REPS), flush=True)
    full, late = np.arange(len(rows)), np.flatnonzero([int(r["image"]) >= 17 for r in rows])
    sec = np.array([int(r["section"]) for r in rows])
    pooled = [np.flatnonzero(sec == s) for s in np.unique(sec) if (sec == s).sum() >= 4]
    print(
        "P3:",
        mirror_test(
            residual(rows, names=MIRROR), scopes={"whole": [full], "late": [late], "pooled": pooled}, rng=rng, reps=REPS
        ),
    )
    z = residual(rows, names=MIRROR)
    for s in pooled:
        print(
            "P3 section", [int(rows[i]["image"]) for i in s[[0, -1]]], round(mirror_value(z, spans=[s]), 2), flush=True
        )
    print("P2 flags, descriptive:", screen(rows), flush=True)
    for image in (31, 32, 33, 38, 39, 40):
        r = next(x for x in rows if int(x["image"]) == image)
        print("page", {k: r[k] for k in ("image", "seg", "section", "stamps", "side", *TEXT, "runes", "bytes")})


def main() -> None:
    """Run the STAGE env stage: controls, plants or real."""
    rng = np.random.default_rng(516)
    {"controls": stage_controls, "plants": stage_plants, "real": stage_real}[os.environ["STAGE"]](rng)


if __name__ == "__main__":
    sys.exit(main())
