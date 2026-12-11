"""Roadmap #004.1: an image-derived transcription of the 75 Liber Primus page JPEGs. Ink components form text lines;
tall ones are runes, small ones separators. Lines whose rune count matches iddqd's train per-rune templates; each
glyph is classified by nearest template and compared with iddqd and scream314.
Usage: lab.py run cicada-liber-primus liber_primus.transcription.image_transcription
"""

import sys

import numpy as np
from PIL import Image
from scipy import ndimage

from liber_primus.core import gematria as lp

PAGES = lp.RAW / "iddqd" / "liber-primus__images--full"
MASTER = lp.RAW / "iddqd" / "liber-primus__transcription--master" / "liber-primus__transcription--master.txt"
IDX = {c: i for i, c in enumerate(lp.RUNES)}
# Width/height of every rune class in this font, measured on agreeing glyphs; a glyph off all of them is a fused pair.
RATIOS = (0.08, 0.09, 0.30, 0.31, 0.36, 0.37, 0.38, 0.39, 0.40, 0.44, 0.45, 0.46, 0.47, 0.57, 0.58, 0.76)
CUTS = np.arange(0.25, 0.76, 0.05)
MIN_SIM = 0.9
SPLIT_SIM = 0.95  # a glyph of a class width is split only if both halves fit this well
SCREAM_DIFFS = (
    998,
    1134,
    1760,
    8688,
    15918,
)  # iddqd stream positions where scream314 differs (parse_transcriptions.py)


def master_lines():
    """Per page, the rune lists of each '/'-ended line (separators dropped)."""
    text = MASTER.read_text(encoding="utf-8").split("Page     : %", 1)[1]
    pages = text.split("%")
    return [[[IDX[c] for c in ln if c in IDX] for ln in pg.split("/")] for pg in pages]


def glyphs(path):
    """Return the ink components and boxes of a page image."""
    img = np.asarray(Image.open(path).convert("RGB")).astype(int)
    ink = img.min(axis=2) < 110
    lab, _n = ndimage.label(ink, structure=np.ones((3, 3)))
    boxes = ndimage.find_objects(lab)
    comps = []
    for k, sl in enumerate(boxes, start=1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        comps.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, h, w, k))
    return lab, comps


def lines_of(comps, *, lab):
    """Return the text lines of rune and separator components."""
    hs = np.array([c[4] for c in comps])
    tall = [c for c in comps if c[4] >= 100]  # numeral and hex lines (65-73 px) would otherwise set the height
    rune_h = float(np.median([c[4] for c in tall])) if tall else 0
    runes = [c for c in comps if 0.6 * rune_h <= c[4] <= 1.4 * rune_h and c[5] <= 1.2 * rune_h]
    runes.sort(key=lambda c: (c[0] + c[1]) / 2)
    rows, cur = [], []
    for c in runes:
        mid = (c[0] + c[1]) / 2
        if cur and mid - np.mean([(x[0] + x[1]) / 2 for x in cur]) > 0.6 * rune_h:
            rows.append(cur)
            cur = []
        cur.append(c)
    if cur:
        rows.append(cur)
    out = []
    for r in rows:
        r.sort(key=lambda c: c[2])
        merged = []
        for c in r:  # merge only nested components: kerned neighbours overlap partly
            if merged and min(c[3], merged[-1][3]) - max(c[2], merged[-1][2]) > 0.9 * min(c[5], merged[-1][5]):
                m = merged[-1]
                merged[-1] = (min(m[0], c[0]), max(m[1], c[1]), min(m[2], c[2]), max(m[3], c[3]), 0, 0, m[6], c[6])
            else:
                merged.append(c)
        for c in comps:  # inner strokes (Y's) are separate components inside a rune's box
            if c[4] < 0.6 * rune_h:
                cx, cy = (c[2] + c[3]) / 2, (c[0] + c[1]) / 2
                for k, m in enumerate(merged):
                    if m[2] < cx < m[3] and m[0] < cy < m[1]:
                        merged[k] = (*m, c[6])
                        break
        out.append(merged)
    return out, rune_h, len(hs)


def align(a, *, b):
    """Global alignment of image-line and master-line rune counts; returns (image index, master index) pairs."""
    n, m = len(a), len(b)
    sc = np.zeros((n + 1, m + 1))
    sc[:, 0] = -np.arange(n + 1)
    sc[0, :] = -np.arange(m + 1)
    for x in range(1, n + 1):
        for y in range(1, m + 1):
            d = abs(a[x - 1] - b[y - 1])
            sc[x, y] = max(
                sc[x - 1, y - 1] + (3 if d == 0 else 1 if d <= 2 else -2), sc[x - 1, y] - 1, sc[x, y - 1] - 1
            )
    out, x, y = [], n, m
    while x and y:
        d = abs(a[x - 1] - b[y - 1])
        if sc[x, y] == sc[x - 1, y - 1] + (3 if d == 0 else 1 if d <= 2 else -2):
            out.append((x - 1, y - 1))
            x, y = x - 1, y - 1
        elif sc[x, y] == sc[x - 1, y] - 1:
            x -= 1
        else:
            y -= 1
    return out[::-1]


def crop(lab, g, rune_h):
    """Return the square crop of a glyph."""
    y0, y1, x0, x1 = g[:4]
    sub = np.isin(lab[y0:y1, x0:x1], g[6:])
    side = int(max(rune_h * 1.3, y1 - y0, x1 - x0))
    box = np.zeros((side, side), bool)
    oy, ox = (side - sub.shape[0]) // 2, (side - sub.shape[1]) // 2
    box[oy : oy + sub.shape[0], ox : ox + sub.shape[1]] = sub
    return (
        np.asarray(Image.fromarray(box.astype(np.uint8) * 255).resize((48, 48), Image.Resampling.BILINEAR), float) / 255
    )


def unsolved_pages():
    """Master page indices inside the unsolved segments (segment numbering as lp.segments)."""
    text = MASTER.read_text(encoding="utf-8").split("Page     : %", 1)[1]
    out, page = set(), 0
    for si, seg in enumerate(text.split("$")):
        for k, _ in enumerate(seg.split("%")):
            if si in lp.UNSOLVED:
                out.add(page + k)
        page += seg.count("%")
    return out


def norm(v):
    """Return the mean-centred, unit-length vectors."""
    v = v - v.mean(axis=-1, keepdims=True)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def edit_align(a, *, b):
    """Levenshtein alignment of two label lists; returns ops (kind, i, j) with kind in = sub ins del."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for x in range(1, n + 1):
        for y in range(1, m + 1):
            d[x, y] = min(d[x - 1, y - 1] + (a[x - 1] != b[y - 1]), d[x - 1, y] + 1, d[x, y - 1] + 1)
    ops, x, y = [], n, m
    while x or y:
        if x and y and d[x, y] == d[x - 1, y - 1] + (a[x - 1] != b[y - 1]):
            ops.append(("=" if a[x - 1] == b[y - 1] else "sub", x - 1, y - 1))
            x, y = x - 1, y - 1
        elif x and d[x, y] == d[x - 1, y] + 1:
            ops.append(("ins", x - 1, None))  # image glyph with no master rune
            x -= 1
        else:
            ops.append(("del", None, y - 1))  # master rune with no image glyph
            y -= 1
    return ops[::-1]


def main():
    """Transcribe the page images and compare them with iddqd and scream314."""
    ml = master_lines()
    mlines = [(pi, li, ln) for pi, pg in enumerate(ml) for li, ln in enumerate(pg) if ln]
    ilines = []
    for path in sorted(PAGES.glob("*.jpg")):
        lab, comps = glyphs(path)
        rows, rh, _ = lines_of(comps, lab=lab)
        for li, r in enumerate(rows):
            splits, off = {}, set()
            for k, g in enumerate(r):
                ratio = (g[3] - g[2]) / (g[1] - g[0])
                if min(abs(ratio - q) for q in RATIOS) > 0.015:
                    off.add(k)
                if ratio >= 0.28:
                    cuts = [int(g[2] + f * (g[3] - g[2])) for f in CUTS]
                    splits[k] = [
                        (
                            crop(lab, (g[0], g[1], g[2], c, 0, 0, *g[6:]), rh),
                            crop(lab, (g[0], g[1], c, g[3], 0, 0, *g[6:]), rh),
                            c,
                        )
                        for c in cuts
                    ]
            ilines.append((path.stem, li, [crop(lab, g, rh) for g in r], [g[:4] for g in r], splits, off))
    pairs = align([len(x[2]) for x in ilines], b=[len(x[2]) for x in mlines])
    eq = [(a, b) for a, b in pairs if len(ilines[a][2]) == len(mlines[b][2])]
    print(
        f"python {sys.version.split()[0]}; image lines {len(ilines)}, master lines {len(mlines)}; aligned pairs "
        f"{len(pairs)}, with equal rune counts {len(eq)} ({sum(len(mlines[b][2]) for _, b in eq)} runes)"
    )
    X = np.array([g.ravel() for a, b in eq for g in ilines[a][2]])
    y = np.array([r for a, b in eq for r in mlines[b][2]])
    page = np.array([ilines[a][0] for a, b in eq for _ in ilines[a][2]])
    box = np.array([b for a, _ in eq for b in ilines[a][3]])
    np.savez_compressed(lp.GLYPHS, X=X, y=y, page=page, box=box)
    print(f"glyphs labelled by position: {len(y)}; classes present {len(set(y.tolist()))}")
    unmatched = sorted({ilines[a][0] for a, b in pairs if len(ilines[a][2]) != len(mlines[b][2])})
    print(f"image pages with an unequal aligned line: {len(unmatched)}")

    Xn = norm(X.astype(np.float32))
    keep = np.ones(len(y), bool)
    for _ in range(3):
        cent = norm(np.stack([Xn[keep & (y == c)].mean(axis=0) for c in range(lp.N)]))
        keep = (Xn @ cent.T).argmax(axis=1) == y
    unsolved = unsolved_pages()
    tally = {"=": 0, "sub": 0, "ins": 0, "del": 0}
    tally_u = dict.fromkeys(tally, 0)
    misaligned, diffs = [], []
    n_split, n_drop, sims, drops = [0], [0], [], []
    start = np.cumsum([0] + [len(x[2]) for x in mlines])
    read, todo, retry = {}, [], []
    preds = {}
    for a in range(len(ilines)):  # every image line, paired or not
        pred, boxes = [], []
        for k, (g, bx) in enumerate(zip(ilines[a][2], ilines[a][3], strict=False)):
            sim = norm(g.ravel().astype(np.float32)) @ cent.T
            best = (float(sim.max()), [int(sim.argmax())], [bx])
            forced = k in ilines[a][5]
            if forced:  # off every class width: take the cut whose weaker half fits best
                best = (-1.0, [], [])
            for left, right, c in ilines[a][4].get(k, []):
                sl, sr = norm(left.ravel().astype(np.float32)) @ cent.T, norm(right.ravel().astype(np.float32)) @ cent.T
                if min(sl.max(), sr.max()) > (best[0] if forced or best[0] < MIN_SIM else max(best[0], SPLIT_SIM)):
                    best = (
                        float(min(sl.max(), sr.max())),
                        [int(sl.argmax()), int(sr.argmax())],
                        [(bx[0], bx[1], bx[2], c), (bx[0], bx[1], c, bx[3])],
                    )
            sims.append(best[0])
            if best[0] < MIN_SIM:  # decoration: spirals, vines, page numerals
                n_drop[0] += 1
                drops.append((ilines[a][0], ilines[a][1], k, round(best[0], 3), forced, bx))
                continue
            pred += best[1]
            boxes += best[2]
            n_split[0] += len(best[1]) - 1
        preds[a] = (pred, boxes)
    for a, b in pairs:
        pred, boxes = preds[a]
        ops = edit_align(pred, b=mlines[b][2])
        bad = sum(o[0] != "=" for o in ops)
        if bad > 0.3 * len(mlines[b][2]):
            retry.append((a, b, pred, boxes, bad))
            continue
        todo.append((a, b, pred, boxes, ops))
    used = {t[1] for t in todo}
    for a, b, pred, boxes, bad in retry:  # count alignment slips at page breaks: re-pair with the nearest fitting line
        near = [
            (sum(o[0] != "=" for o in edit_align(pred, b=mlines[c][2])) / len(mlines[c][2]), c)
            for c in range(max(0, b - 8), min(len(mlines), b + 9))
            if c not in used
        ]
        r, c = min(near) if near else (1.0, b)
        if r > 0.3 and len(pred) >= 8:  # long enough to place anywhere: a whole page may be offset
            r, c = min(
                (sum(o[0] != "=" for o in edit_align(pred, b=mlines[k][2])) / len(mlines[k][2]), k)
                for k in range(len(mlines))
                if k not in used
            )
        if r > 0.3:
            misaligned.append((ilines[a][0], ilines[a][1], mlines[b][0], mlines[b][1], bad, len(mlines[b][2])))
            print(f"   unpaired image {ilines[a][0]} line {ilines[a][1]}: {lp.latin(pred)}")
            continue
        used.add(c)
        todo.append((a, c, pred, boxes, edit_align(pred, b=mlines[c][2])))
    print(f"line pairs re-paired after a count-alignment slip: {len(retry) - len(misaligned)}")
    used_a = {t[0] for t in todo}
    late = 0
    for c, (_pi, _li, ln) in enumerate(mlines):  # master lines still unread: search every unused image line
        if c in used or len(ln) < 4:
            continue
        cand = [
            (sum(o[0] != "=" for o in edit_align(preds[a][0], b=ln)) / len(ln), a) for a in preds if a not in used_a
        ]
        r, a = min(cand) if cand else (1.0, -1)
        if r <= 0.3:
            used.add(c)
            used_a.add(a)
            todo.append((a, c, *preds[a], edit_align(preds[a][0], b=ln)))
            late += 1
    print(f"master lines paired by searching all unused image lines: {late}")
    for a, b, pred, boxes, ops in todo:
        for kind, gi, mj in ops:
            tally[kind] += 1
            if mj is not None:
                read[start[b] + mj] = pred[gi] if gi is not None else -1
            if mlines[b][0] in unsolved:
                tally_u[kind] += 1
            if kind != "=":
                diffs.append(
                    (
                        kind,
                        ilines[a][0],
                        ilines[a][1],
                        gi,
                        mlines[b][0],
                        mlines[b][1],
                        mj,
                        lp.LATIN[pred[gi]] if gi is not None else "-",
                        lp.LATIN[mlines[b][2][mj]] if mj is not None else "-",
                        boxes[gi] if gi is not None else None,
                    )
                )
    covered = {(mlines[t[1]][0], mlines[t[1]][1]) for t in todo}
    for pi, li, ln in mlines:
        if (pi, li) not in covered:
            print(
                f"   uncovered master page {pi} line {li}: {len(ln)} runes, {'unsolved' if pi in unsolved else 'solved'}"
            )
    total_master = sum(len(x[2]) for x in mlines)
    total_u = sum(len(x[2]) for x in mlines if x[0] in unsolved)
    print(
        f"fused glyphs split: {n_split[0]}; glyphs dropped below similarity {MIN_SIM}: {n_drop[0]}; similarity "
        f"percentiles 1/5/50: {np.percentile(sims, [1, 5, 50]).round(3).tolist()}"
    )
    for dr in drops:
        print(f"   drop image {dr[0]} line {dr[1]} glyph {dr[2]} similarity {dr[3]} off-width {dr[4]} box {dr[5]}")
    print(f"line pairs set aside as misaligned (>30% edits): {len(misaligned)}")
    for m in misaligned:
        print(f"   image {m[0]} line {m[1]} ~ master page {m[2]} line {m[3]}: {m[4]} edits of {m[5]}")
    print(
        f"all pages: master runes {total_master}; in kept line pairs: matches {tally['=']}, substitutions "
        f"{tally['sub']}, image-only glyphs {tally['ins']}, master-only runes {tally['del']}; master lines covered "
        f"{len(covered)} of {len(mlines)}"
    )
    print(
        f"unsolved pages: master runes {total_u}; matches {tally_u['=']}, substitutions {tally_u['sub']}, "
        f"image-only {tally_u['ins']}, master-only {tally_u['del']}"
    )
    stream = [r for x in mlines for r in x[2]]
    for i in SCREAM_DIFFS:
        print(
            f"   iddqd/scream314 disagreement at iddqd rune {i}: iddqd {lp.LATIN[stream[i]]}, image "
            f"{lp.LATIN[read[i]] if read.get(i, -1) >= 0 else 'unread'}"
        )
    upos = {start[b] + j for b in range(len(mlines)) if mlines[b][0] in unsolved for j in range(len(mlines[b][2]))}
    both = [i for i in sorted(upos) if read.get(i, -1) >= 0 and read.get(i + 1, -1) >= 0 and i + 1 in upos]
    dbl = sum(read[i] == read[i + 1] for i in both)
    print(
        f"unsolved pages, image-read adjacent pairs {len(both)}: doublets {dbl}, share {dbl / len(both):.4f}; "
        f"master on the same pairs {sum(stream[i] == stream[i + 1] for i in both) / len(both):.4f}"
    )
    seq = np.array([read[i] for i in sorted(upos) if read.get(i, -1) >= 0])
    cols = [lp.ioc(seq[j::L]) for L in range(1, 31) for j in range(L)]
    print(
        f"unsolved pages, image-read stream {len(seq)} runes: IoC {lp.ioc(seq):.3f}; column IoC over periods 1-30 "
        f"{min(cols):.3f}-{max(cols):.3f}"
    )
    for dd in diffs:
        print(
            f"   {dd[0]} image {dd[1]} line {dd[2]} glyph {dd[3]} ~ master page {dd[4]} line {dd[5]} rune {dd[6]}: "
            f"image {dd[7]} master {dd[8]} box {dd[9]}"
        )


if __name__ == "__main__":
    sys.exit(main())
