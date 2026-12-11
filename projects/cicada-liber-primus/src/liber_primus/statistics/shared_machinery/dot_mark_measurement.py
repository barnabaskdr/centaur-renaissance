"""Round #515's measurement: every dot mark in the page images with its pixel place. A rune row's marks are small ink
components in its band; components closer than GROUP px join one mark. Rows pair with master lines through
d1_transcribe's alignment; each master separator was checked on the image.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.dot_mark_measurement
"""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.transcription import image_transcription as d

OUT = lp.RESULTS / "r515"
DOT = (6, 26)
GROUP = 34


def page_marks(path) -> dict:
    """Return rows of rune boxes (top, bottom, left, right) and of marks (x, y, width, height, ink, dots, red)."""
    lab, comps = d.glyphs(path)
    rows, rune_h, _ = d.lines_of(comps, lab=lab)
    img = np.asarray(d.Image.open(path).convert("RGB")).astype(int)
    out = []
    small = [c for c in comps if DOT[0] <= c[4] <= DOT[1] and DOT[0] <= c[5] <= DOT[1]]
    for r in rows:
        if len(r) < 3:
            continue
        top, bot = np.median([c[0] for c in r]), np.median([c[1] for c in r])
        left, right = r[0][2], r[-1][3]
        here = []
        for c in small:
            cy, cx = (c[0] + c[1]) / 2, (c[2] + c[3]) / 2
            inside = any(g[2] <= cx <= g[3] and g[6:].count(c[6]) for g in r)
            if top <= cy <= bot and left - 70 <= cx <= right + 70 and not inside:
                here.append(c)
        here.sort(key=lambda c: c[2])
        groups: list[list] = []
        for c in here:
            if groups and c[2] - max(g[3] for g in groups[-1]) < GROUP:
                groups[-1].append(c)
            else:
                groups.append([c])
        marks = []
        for g in groups:
            y0, y1 = min(c[0] for c in g), max(c[1] for c in g)
            x0, x1 = min(c[2] for c in g), max(c[3] for c in g)
            ids = np.isin(lab[y0:y1, x0:x1], [c[6] for c in g])
            rgb = img[y0:y1, x0:x1][ids]
            ys, xs = np.nonzero(ids)
            marks.append(
                (
                    x0 + float(xs.mean()),
                    y0 + float(ys.mean()),
                    x1 - x0,
                    y1 - y0,
                    int(ids.sum()),
                    len(g),
                    bool(rgb[:, 0].mean() > 120),
                )
            )
        out.append(
            {
                "boxes": [tuple(int(v) for v in c[:4]) for c in r],
                "marks": marks,
                "top": float(top),
                "bot": float(bot),
            }
        )
    return {"page": path.stem, "rows": out, "rune_h": rune_h}


def main() -> None:
    """Measure the dot marks of every page image and print the mark sizes."""
    paths = sorted(d.PAGES.glob("*.jpg"))
    with ProcessPoolExecutor(max_workers=10) as pool:
        pages = list(pool.map(page_marks, paths))
    print(f"python {sys.version.split()[0]}; pages {len(pages)}", flush=True)
    sizes = Counter((m[5], m[6]) for p in pages for r in p["rows"] for m in r["marks"])
    print("mark sizes (dots, red):", sorted(sizes.items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "pages.npy", np.array(pages, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
