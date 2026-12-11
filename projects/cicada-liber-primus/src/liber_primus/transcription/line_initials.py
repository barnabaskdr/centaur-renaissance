"""Roadmap #004.1 residue: the first-of-line runes d1_transcribe leaves unread. Large solid initials are cropped whole;
runes whose staff meets the border vine are cut from the line band. Both are read by d1_transcribe's templates and
compared with iddqd; accuracy is reported, not assumed.
Usage: lab.py run cicada-liber-primus liber_primus.transcription.line_initials
"""

import re
import sys

import numpy as np
from scipy import ndimage

from liber_primus.core import gematria as lp
from liber_primus.transcription import image_transcription as d

CASE = re.compile(r"del image (\d+) line (\d+) glyph None ~ master page \d+ line \d+ rune 0: image - master (\w+)")


def templates():
    """Return the rune templates and the staff width."""
    z = np.load(lp.GLYPHS)
    xn, y = d.norm(z["X"].astype(np.float32)), z["y"]
    keep = np.ones(len(y), bool)
    for _ in range(3):
        cent = d.norm(np.stack([xn[keep & (y == c)].mean(axis=0) for c in range(lp.N)]))
        keep = (xn @ cent.T).argmax(axis=1) == y
    staff = float(np.median([b[3] - b[2] for b, c in zip(z["box"], y, strict=False) if lp.LATIN[c] == "I"]))
    return cent, staff


def read(mask, rh, cent):
    """Return the best template, its similarity and its margin for a crop."""
    lab = mask.astype(int)
    sim = d.norm(d.crop(lab, (0, mask.shape[0], 0, mask.shape[1], 0, 0, 1), rh).ravel().astype(np.float32)) @ cent.T
    order = np.argsort(sim)[::-1]
    return int(order[0]), float(sim[order[0]]), float(sim[order[0]] - sim[order[1]])


def initial(lab, *, comps, first, rh):
    """A solid initial left of the line's first glyph, 1.4-6 rune heights tall; opening strips a touching vine."""
    near = [
        c
        for c in comps
        if 1.4 * rh < c[4] <= 6 * rh
        and c[5] <= 6 * rh
        and c[3] <= first[2] + 5
        and first[2] - c[3] < 2 * rh
        and c[0] < first[1]
        and c[1] > first[0]
    ]
    if near:
        c = max(near, key=lambda c: c[4] * c[5])
        return [lab[c[0] : c[1], c[2] : c[3]] == c[6]]
    r0, c0 = max(0, int(first[0] - 4 * rh)), max(0, int(first[2] - 3 * rh))
    yy, xx = np.ogrid[-8:9, -8:9]
    op = ndimage.binary_opening(lab[r0 : int(first[1] + 4 * rh), c0 : first[2]] > 0, structure=yy**2 + xx**2 <= 64)
    sub, _ = ndimage.label(op)
    blobs = [
        (sl, k)
        for k, sl in enumerate(ndimage.find_objects(sub), start=1)
        if 1.4 * rh < sl[0].stop - sl[0].start <= 6 * rh
        and r0 + sl[0].start < first[1]
        and r0 + sl[0].stop > first[0]
        and first[2] - (c0 + sl[1].stop) < 2 * rh
    ]
    if not blobs:
        return []
    sl, k = max(blobs, key=lambda b: int((sub[b[0]] == b[1]).sum()))
    return [sub[sl] == k]


def vine_rune(lab, *, comps, first, rh, staff):
    """The rune fused to the border: frame pixels in the line band, minus columns where the frame leaves the band."""
    y0, y1 = first[0], first[1]
    for b in (c for c in comps if c[4] > 3 * rh and c[0] < y0 - 3 and c[1] > y1 + 2 and c[2] < first[2]):
        frame = lab[:, b[2] : first[2]] == b[6]
        vine = ndimage.binary_dilation(frame[y0 - 3] | frame[y1 + 2], iterations=2)
        band = frame[y0:y1].copy()
        band[:, vine] = False
        sub, _ = ndimage.label(band, structure=np.ones((3, 3)))
        pieces = [
            (sl, k)
            for k, sl in enumerate(ndimage.find_objects(sub), start=1)
            if sl is not None and sl[0].stop - sl[0].start >= 0.5 * rh and first[2] - (b[2] + sl[1].stop) < 0.6 * rh
        ]
        if not pieces:
            continue
        sl, k = max(pieces, key=lambda p: p[0][1].stop)
        m = sub[:, sl[1]] == k
        cols = np.flatnonzero(vine)
        if len(cols) and sl[1].start - cols[cols < sl[1].start].max(initial=-99) > 3:
            return [m]
        w = round(staff)
        staffed = np.zeros((m.shape[0], m.shape[1] + w), bool)  # the staff the vine swallowed, restored on the left
        staffed[:, w:] = m
        staffed[:, :w] = True
        return [m, staffed]
    return []


def main():
    """Read the first-of-line runes d1_transcribe leaves unread and report accuracy."""
    cent, staff = templates()
    cases = [
        (p, int(li), want)
        for p, li, want in CASE.findall((lp.RESULTS / "transcription" / "d1_transcribe_2026-10-29.out").read_text())
    ]
    print(f"python {sys.version.split()[0]}; unread first-of-line runes {len(cases)}; staff width {staff:.0f} px")
    cache, rows = {}, []
    for pg, li, want in cases:
        if pg not in cache:
            lab, comps = d.glyphs(d.PAGES / f"{pg}.jpg")
            lines, rh, _ = d.lines_of(comps, lab=lab)
            cache = {pg: (lab, comps, lines, rh)}
        lab, comps, lines, rh = cache[pg]
        first = lines[li][0]
        for kind, ms in (
            ("initial", initial(lab, comps=comps, first=first, rh=rh)),
            ("vine", vine_rune(lab, comps=comps, first=first, rh=rh, staff=staff)),
        ):
            if ms:
                c, sim, margin = max((read(m, rh, cent) for m in ms), key=lambda r: r[1])
                rows.append((kind, pg, li, want, lp.LATIN[c], sim, margin))
                break
        else:
            rows.append(("none", pg, li, want, "-", 0.0, 0.0))
    for kind in ("initial", "vine", "none"):
        rs = [r for r in rows if r[0] == kind]
        print(f"{kind}: {len(rs)} found; top template equals iddqd in {sum(r[3] == r[4] for r in rs)}")
        for r in rs:
            print(f"   image {r[1]} line {r[2]}: iddqd {r[3]}, image {r[4]} (similarity {r[5]:.3f}, margin {r[6]:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
