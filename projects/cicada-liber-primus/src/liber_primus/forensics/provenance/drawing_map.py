"""Round #516's drawing map: every non-text figure on all 75 images, matched across pages under flips and turns. Runes,
marks and rows come out by component through d1_transcribe; figures are ink blocks at quarter scale. LABELS names
figures read by eye; main stops if a label finds no figure or two, or if #177's facts do not reproduce.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.drawing_map
"""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import fft, ndimage

from liber_primus.core import gematria as lp
from liber_primus.forensics.provenance import drawing_stamps as r177
from liber_primus.transcription import image_transcription as d

OUT = lp.RESULTS / "r516"
SCALE = 4
GAP = 8
FLOOR = 25
LIGHT = 215
RED = 60
HALO = 5
LETTER = 28
BLOCK = 150
DOT = 26
BIG_DOT = 40
RUNE_H = (14, 28)
SIZE_TOL = 0.08
SAME = 0.8
ORIENT = ("same", "left-right", "top-bottom", "half turn", "quarter", "three quarter")
BAND = 24
TOL = 60
NOT_ART = {(5, 1576, 2700): "numerals", (73, 1194, 1490): "hash", (9, 810, 2832): "row end"}
LABELS = {
    (1, 1192, 396): "corner ornament",
    (1, 384, 1858): "cicada vines",
    (3, 1196, 1742): "leaf arch",
    (5, 1198, 1690): "cicada",
    (6, 1208, 1806): "hooded tablet",
    (9, 1178, 2058): "cicada",
    (10, 1200, 1880): "hooded pair",
    (13, 1198, 1172): "cicada",
    (14, 1200, 3370): "lying figure",
    (17, 1190, 638): "curl",
    (17, 2098, 1280): "cross",
    (20, 404, 1126): "spiral vine upper",
    (20, 344, 2244): "spiral vine lower",
    (24, 1162, 3018): "five dots",
    (25, 284, 1782): "branching tree",
    (31, 1430, 2340): "mayfly",
    (32, 1150, 1604): "infinity sign",
    (39, 1190, 2432): "sideways cross",
    (41, 314, 1790): "fly",
    (44, 1214, 686): "wing",
    (49, 1182, 2666): "blurred tree",
    (50, 1216, 1744): "three dots",
    (50, 1210, 3254): "mark above text",
    (56, 1298, 1694): "three small dots",
    (57, 300, 1818): "leafy vine",
    (70, 1198, 2908): "cicada wide",
    (72, 1198, 1962): "grey tree",
    (74, 1220, 2576): "stippled moth",
}


def art(path) -> tuple[np.ndarray, np.ndarray]:
    """Return quarter-scale black and red ink with text out; the light threshold keeps grey drawings."""
    lab, comps = d.glyphs(path)
    rows, rune_h, _ = d.lines_of(comps, lab=lab)
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    ink = rgb.min(axis=2) < LIGHT
    red = rgb[..., 0] - rgb[..., 1] > RED
    area = np.bincount(lab.ravel())
    text = []
    for r in rows:
        if len(r) < 3:
            continue
        top, bot = min(g[0] for g in r) - BAND, max(g[1] for g in r) + BAND
        left, right = r[0][2] - 120, r[-1][3] + 120
        text += [
            c[6]
            for c in comps
            if c[0] >= top
            and c[1] <= bot
            and c[2] >= left
            and c[3] <= right
            and c[4] <= 1.4 * rune_h
            and not (c[4] >= BIG_DOT and c[5] >= BIG_DOT and area[c[6]] >= 0.65 * c[4] * c[5])
        ]
    ink &= ~ndimage.binary_dilation(np.isin(lab, text), iterations=HALO)
    black = ink & ~ndimage.binary_dilation(red, iterations=HALO)
    return quarter(black), quarter(ink & red)


def quarter(ink: np.ndarray) -> np.ndarray:
    """Return a boolean ink mask reduced to quarter scale by blocks."""
    h, w = ink.shape
    return ink[: h - h % SCALE, : w - w % SCALE].reshape(h // SCALE, SCALE, w // SCALE, SCALE).any(axis=(1, 3))


def textlike(crop: np.ndarray) -> bool:
    """A block is lettering when it is short and made of many pieces, none larger than a rune."""
    lab, n = ndimage.label(crop)
    big = max((max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in ndimage.find_objects(lab)), default=0)
    return (n >= 6 and big <= LETTER and crop.shape[0] <= BLOCK) or RUNE_H[0] <= crop.shape[0] <= RUNE_H[1]


def round_dot(c: np.ndarray) -> bool:
    """Return whether a component is a round dot of the drawing dot size."""
    return BIG_DOT / SCALE <= max(c.shape) <= DOT and min(c.shape) >= 0.7 * max(c.shape) and c.mean() >= 0.65


def figures(i: int, *, small: np.ndarray, kind: str) -> list[dict]:
    """Return the figure and dot components of one image mask as entries."""
    lab, _ = ndimage.label(ndimage.binary_dilation(small, iterations=GAP))
    out, dots = [], []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        crop = small[sl] & (lab[sl] == k)
        ys, xs = np.nonzero(crop)
        y0, x0 = sl[0].start + ys.min(), sl[1].start + xs.min()
        c = crop[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        if kind == "art" and round_dot(c):
            dots.append((y0, x0, c))
        elif c.sum() >= FLOOR and not textlike(c):
            out.append(entry(i, kind, y0, x0, c))
    if len(dots) >= 3:
        y0 = min(y for y, _, _ in dots)
        x0 = min(x for _, x, _ in dots)
        whole = np.zeros(
            (max(y + c.shape[0] for y, _, c in dots) - y0, max(x + c.shape[1] for _, x, c in dots) - x0), bool
        )
        for y, x, c in dots:
            whole[y - y0 : y - y0 + c.shape[0], x - x0 : x - x0 + c.shape[1]] = c
        out.append(entry(i, "dots", y0, x0, whole))
    return out


def entry(i: int, kind: str, y0: int, x0: int, c: np.ndarray) -> dict:
    """Return the record of one figure: image, kind, position and size."""
    cx = (x0 + c.shape[1] / 2) * SCALE
    return {
        "image": i,
        "kind": kind,
        "x": int(cx),
        "y": int((y0 + c.shape[0] / 2) * SCALE),
        "w": c.shape[1] * SCALE,
        "h": c.shape[0] * SCALE,
        "ink": int(c.sum()) * SCALE**2,
        "side": "left" if cx < 1000 else "right" if cx > 1400 else "centre",
        "crop": c,
    }


def turned(c: np.ndarray, k: int) -> np.ndarray:
    """Return a figure mask under one of six flips and turns."""
    return (c, c[:, ::-1], c[::-1, :], c[::-1, ::-1], np.rot90(c), np.rot90(c, 3))[k]


def overlap(a: np.ndarray, *, b: np.ndarray) -> float:
    """Best intersection over union of two crops over all shifts, by padded correlation."""
    h, w = a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]
    fa = fft.rfft2(a.astype(np.float32), s=(h, w))
    fb = fft.rfft2(b[::-1, ::-1].astype(np.float32), s=(h, w))
    both = float(fft.irfft2(fa * fb, s=(h, w)).max())
    return both / (a.sum() + b.sum() - both)


def similar(a: np.ndarray, *, b: np.ndarray) -> tuple[float, int]:
    """Return the best similarity of two figure masks over flips and turns, and the turn."""
    best, way = 0.0, -1
    for k in range(6):
        t = turned(b, k)
        if abs(t.shape[0] - a.shape[0]) > SIZE_TOL * a.shape[0] + 4:
            continue
        if abs(t.shape[1] - a.shape[1]) > SIZE_TOL * a.shape[1] + 4:
            continue
        v = overlap(a, b=t)
        if v > best:
            best, way = v, k
    return best, way


def near(figs: list[dict], key: tuple[int, int, int]) -> list[dict]:
    """Return the figures on an image within a tolerance of a given position."""
    return [f for f in figs if f["image"] == key[0] and abs(f["x"] - key[1]) + abs(f["y"] - key[2]) <= TOL]


def named(figs: list[dict]) -> list[dict]:
    """Drop NOT_ART, then label each figure from its stamp; stop on a key that finds no figure or two."""
    gone = [id(f) for key in NOT_ART for f in near(figs, key)]
    if not len(gone) >= len(NOT_ART):
        raise ValueError("failed check: len(gone) >= len(NOT_ART)")
    figs = [f for f in figs if id(f) not in gone]
    names = {}
    for key, name in LABELS.items():
        hit = near(figs, key)
        if len(hit) != 1:
            sys.exit(f"label {key} {name} found {len(hit)} figures")
        names[hit[0]["stamp"]] = name
    for f in figs:
        f["label"] = names.get(f["stamp"], "initial" if f["kind"] == "initial" else "")
    return figs


def stamps(figs: list[dict]) -> None:
    """Join figures matching above SAME; orientation is read against the stamp's first figure."""
    n = len(figs)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    with ThreadPoolExecutor(10) as pool:
        got = list(pool.map(lambda p: similar(figs[p[0]]["crop"], b=figs[p[1]]["crop"]), pairs, chunksize=64))
    for (a, b), (v, _) in zip(pairs, got, strict=True):
        if v >= SAME:
            parent[find(b)] = find(a)
    ids = sorted({find(i) for i in range(n)})
    for i, f in enumerate(figs):
        root = find(i)
        f["stamp"] = ids.index(root)
        f["orient"] = ORIENT[similar(figs[root]["crop"], b=f["crop"])[1]] if root != i else "same"
    print(f"figures {n}, stamps {len(ids)}, matched pairs {sum(v >= SAME for v, _ in got)}", flush=True)


def check(figs: list[dict]) -> None:
    """Stop unless #177's facts reproduce: the tree's sides, the vines on every group I page, one five-dot stamp."""
    by = {}
    for f in figs:
        by.setdefault(f["stamp"], []).append(f)
    tree = max(by.values(), key=lambda fs: len({f["image"] for f in fs if 25 <= f["image"] <= 31}))
    sides = {f["image"]: f["side"] for f in tree if 25 <= f["image"] <= 31}
    print("tree sides:", sorted(sides.items()), flush=True)
    if not ({sides.get(p) for p in (25, 27, 29, 31)} == {"left"} and {sides.get(p) for p in (26, 28, 30)} == {"right"}):
        raise ValueError(
            "failed check: {sides.get(p) for p in (25, 27, 29, 31)} == {'left'} and {sides.get(p) for p in (26, 28, 30)} == {'right'}"
        )
    vines = {f["image"] for fs in by.values() if len({g["image"] for g in fs} & set(range(57, 73))) >= 14 for f in fs}
    print("group I pages carrying one stamp:", len(vines & set(range(57, 73))), flush=True)
    if not len(vines & set(range(57, 73))) == 16:
        raise ValueError("failed check: len(vines & set(range(57, 73))) == 16")
    five = {f["image"]: f for f in figs if f["kind"] == "dots" and f["image"] in r177.DOTS}
    print("five dots:", [(i, f["x"], f["y"], f["stamp"], f["orient"]) for i, f in sorted(five.items())], flush=True)
    if not (set(five) == set(r177.DOTS) and len({f["stamp"] for f in five.values()}) == 1):
        raise ValueError("failed check: set(five) == set(r177.DOTS) and len({f['stamp'] for f in five.values()}) == 1")
    if not (abs(five[24]["y"] + five[40]["y"] - 3675) <= 8 and abs(five[24]["x"] + five[73]["x"] - 2402) <= 8):
        raise ValueError(
            "failed check: abs(five[24]['y'] + five[40]['y'] - 3675) <= 8 and abs(five[24]['x'] + five[73]['x'] - 2402) <= 8"
        )


def sheets(figs: list[dict]) -> None:
    """Write contact sheets with each figure boxed and numbered by stamp, for the eye check."""
    w, h = 300, 450
    names = sorted(d.PAGES.glob("*.jpg"))
    for s in range(0, 75, 15):
        sheet = Image.new("RGB", (5 * w, 3 * h), "white")
        for k, path in enumerate(names[s : s + 15]):
            im = Image.open(path).convert("RGB").resize((w, h))
            dr = ImageDraw.Draw(im)
            for f in figs:
                if f["image"] == int(path.stem):
                    x, y, a, b = f["x"] / 8, f["y"] / 8, f["w"] / 16, f["h"] / 16
                    dr.rectangle((x - a, y - b, x + a, y + b), outline=(0, 90, 220))
                    dr.text((x - a + 2, y - b + 2), str(f["stamp"]), fill=(220, 0, 0))
            dr.text((3, 3), path.stem, fill=(0, 150, 0))
            sheet.paste(im, (k % 5 * w, k // 5 * h))
        sheet.save(OUT / f"sheet_{s:02d}.png")


def main() -> None:
    """Map every drawing across the pages, check the labels and #177 facts, and write the map."""
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(d.PAGES.glob("*.jpg"))
    if not r177.DOTS == [24, 40, 73]:
        raise ValueError("failed check: r177.DOTS == [24, 40, 73]")
    figs = []
    with ThreadPoolExecutor(10) as pool:
        for i, (black, red) in enumerate(pool.map(art, paths)):
            figs += figures(i, small=black, kind="art") + figures(i, small=red, kind="initial")
    print(
        f"python {sys.version.split()[0]}; figures {len(figs)} on {len({f['image'] for f in figs})} images", flush=True
    )
    stamps(figs)
    figs = named(figs)
    sheets(figs)
    check(figs)
    missing = [f for f in figs if not f["label"]]
    if missing:
        raise ValueError([(f["image"], f["x"], f["y"], f["w"], f["h"]) for f in missing])
    keys = ("image", "kind", "label", "stamp", "x", "y", "w", "h", "ink", "side", "orient")
    with open(OUT / "figures.csv", "w", newline="") as fh:
        out = csv.DictWriter(fh, keys)
        out.writeheader()
        out.writerows({k: f[k] for k in keys} for f in sorted(figs, key=lambda f: (f["image"], f["y"])))


if __name__ == "__main__":
    main()
