"""Round #515: dots as geometry. D1 reads marks as points on pages, stacks and mirror folds against words shuffled
inside each row; D2 reads them along the stream against words shuffled inside segments; D3 reads each dot's pixel
offsets against offsets shuffled inside pages. STAGE picks one step; marks come from dot_mark_measurement.py.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.dot_geometry_battery
"""

import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from ripser import ripser
from scipy.spatial import KDTree

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import dot_mark_measurement as marks
from liber_primus.statistics.shared_machinery import first_departure_battery as s1
from liber_primus.transcription import image_transcription as d

NULLS = 2000
EXTENDED = 24000
CHUNKS = 24
PARTS = ("D1", "D2", "D3")
Q = 1 - 0.005 / len(PARTS)
BAND = 0.5
PLANTS = 10
TOL = 24.0
WIDTH = 2400
BIN_X, BIN_Y = 24, 130
NX, NY = WIDTH // BIN_X, 3600 // BIN_Y
TAU = 180
RUNE_PX, GAP_PX = 47.0, 36.0
STOP_SHARE = 0.058
TRIES = 300
TOP = 3
OUT = marks.OUT
Prime = np.ones(20000, bool)
Prime[:2] = False
for _p in range(2, 142):
    Prime[_p * _p :: _p] = False


@dataclass(frozen=True, slots=True)
class Row:
    """Fragments between marks: w widths, s steps from one fragment's end to the next, o mark offsets inside a step."""

    left: float
    y: float
    w: np.ndarray
    s: np.ndarray
    o: np.ndarray
    stop: np.ndarray
    fixed_x: np.ndarray
    fixed_stop: np.ndarray


Layout = list[list[Row]]


def make_row(rec: dict) -> Row:
    """Return the row of marks and gaps for one image record."""
    box = rec["boxes"]
    right = np.array([b[3] for b in box], float)
    left = np.array([b[2] for b in box], float)
    w, s, o, stop, fx, fs = [], [], [], [], [], []
    begin, last_gap = 0, -2
    for m in rec["marks"]:
        gap = int((right <= m[0]).sum()) - 1
        is_stop = m[5] >= 2
        if gap < 0 or gap >= len(box) - 1 or gap == last_gap:
            fx.append(m[0])
            fs.append(is_stop)
            continue
        w.append(right[gap] - left[begin])
        s.append(left[gap + 1] - right[gap])
        o.append(m[0] - right[gap])
        stop.append(is_stop)
        begin, last_gap = gap + 1, gap
    w.append(right[-1] - left[begin])
    return Row(
        float(left[0]),
        (rec["top"] + rec["bot"]) / 2,
        np.array(w),
        np.array(s),
        np.array(o),
        np.array(stop, bool),
        np.array(fx),
        np.array(fs, bool),
    )


def typeset(r: Row, *, order: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Lay a row out with fragments 1..k-1 and the marks before them in the given order; the row's ends stay."""
    k = len(r.s)
    if k == 0:
        return r.fixed_x, r.fixed_stop
    idx = np.arange(k - 1) if order is None else order
    steps = r.s[:-1][idx] + r.w[1:-1][idx]
    begin = r.left + r.w[0] + np.r_[0.0, np.cumsum(steps)]
    x = np.r_[begin[:-1] + r.o[:-1][idx], begin[-1] + r.o[-1]]
    return np.r_[x, r.fixed_x], np.r_[r.stop[:-1][idx], r.stop[-1], r.fixed_stop]


def flat(page: list[Row], orders: list[np.ndarray | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the x, y and stop arrays of a page typeset in the given orders."""
    done = [typeset(r, order=o) for r, o in zip(page, orders, strict=True)]
    x = np.concatenate([p[0] for p in done]) if done else np.zeros(0)
    y = np.concatenate([np.full(len(p[0]), r.y) for p, r in zip(done, page, strict=True)]) if done else np.zeros(0)
    stop = np.concatenate([p[1] for p in done]) if done else np.zeros(0, bool)
    return x, y, stop


def shuffled(rng: np.random.Generator, lay: Layout) -> list:
    """Return the pages typeset with words shuffled inside each row."""
    return [flat(p, [rng.permutation(len(r.s) - 1) if len(r.s) > 2 else None for r in p]) for p in lay]


def raster(x: np.ndarray, *, y: np.ndarray) -> np.ndarray:
    """Return a boolean occupancy grid of mark positions."""
    a = np.zeros((NY, NX), bool)
    i = np.clip((y / BIN_Y).astype(int), 0, NY - 1)
    j = np.clip((x / BIN_X).astype(int), 0, NX - 1)
    a[i, j] = True
    a[i, np.minimum(j + 1, NX - 1)] = True
    a[i, np.maximum(j - 1, 0)] = True
    return a


def rivers(x: np.ndarray, *, y: np.ndarray) -> tuple[int, int]:
    """Pairs of marks in adjacent rows within TOL, and the longest such chain; rows are the distinct y values."""
    rows = np.unique(y)
    pairs, best = 0, 1
    prev_x, prev_len = np.empty(0), np.empty(0, int)
    for k, v in enumerate(rows):
        cur = x[y == v]
        length = np.ones(len(cur), int)
        if k and rows[k] - rows[k - 1] < 2 * BIN_Y:
            near = np.abs(cur[:, None] - prev_x[None, :]) <= TOL
            pairs += int(near.sum())
            length += (near * prev_len[None, :]).max(axis=1, initial=0)
        best = max(best, int(length.max(initial=1)))
        prev_x, prev_len = cur, length
    return pairs, best


ANGLES = np.deg2rad(np.r_[np.arange(0, 70, 2), np.arange(112, 180, 2)])
COS, SIN = np.cos(ANGLES), np.sin(ANGLES)


def hough(x: np.ndarray, *, y: np.ndarray) -> int:
    """Most marks on one line, near-horizontal lines left out because a row is one; angle measured from y."""
    rho = (np.outer(x, COS) + np.outer(y, SIN)) / (TOL / 2)
    cells = np.floor(rho).astype(np.int64) + 2000
    best = 0
    for col in cells.T:
        best = max(best, int(np.bincount(col).max()))
    return best


def fold_overlap(a: np.ndarray, *, b: np.ndarray) -> float:
    """Return the overlap count of two mark grids."""
    return float((a & b).sum())


def stats_page(pages: list) -> dict[str, float]:
    """Return part D1 from per-page x, y, stop arrays; pools over pages so short pages cannot dominate one z."""
    nn, pair, chain, line, fftp, h1, h0 = [], [], [], [], [], [], []
    rast, stops = [], []
    self_fold = np.zeros(3)
    for x, y, stop in pages:
        n = len(x)
        if n < 8:
            continue
        pts = np.c_[x, y]
        nn.append(KDTree(pts).query(pts, k=2)[0][:, 1].mean())
        p, c = rivers(x, y=y)
        pair.append(p / n)
        chain.append(c)
        line.append(hough(x, y=y))
        a = raster(x, y=y)
        rast.append(a)
        stops.append(raster(x[stop], y=y[stop]))
        v = a.astype(float) - a.mean(axis=1, keepdims=True)
        pw = np.abs(np.fft.rfft2(v)) ** 2
        pw[0, 0] = 0
        fftp.append(np.log(pw.max() / pw[pw > 0].mean()))
        self_fold += [
            fold_overlap(a, b=a[:, ::-1]) / a.sum(),
            fold_overlap(a, b=a[::-1, :]) / a.sum(),
            fold_overlap(a, b=a[::-1, ::-1]) / a.sum(),
        ]
        dg = ripser(pts / BIN_Y, maxdim=1)["dgms"]
        one = dg[1][:, 1] - dg[1][:, 0] if len(dg[1]) else np.zeros(1)
        h1.append(one.max())
        h0.append(np.sort(dg[0][:-1, 1])[-1])
    r = np.array(rast)
    f = r.reshape(len(r), -1).astype(np.int32)
    same = (f @ f.T).astype(float)
    flipped = (f @ r[:, :, ::-1].reshape(len(r), -1).astype(np.int32).T).astype(float)
    turned = (f @ r[:, ::-1, ::-1].reshape(len(r), -1).astype(np.int32).T).astype(float)
    size = np.sqrt(np.outer(np.diag(same), np.diag(same)))
    off = ~np.eye(len(r), dtype=bool)
    near = np.arange(len(r) - 1)
    st = np.array(stops).reshape(len(r), -1).astype(np.int32)
    col = r.sum(axis=(0, 1)).astype(float)
    env = np.convolve(col, np.ones(15) / 15, mode="same")
    centre = env > 0
    st_col = np.array(stops).sum(axis=(0, 1)).astype(float)
    e = col[centre] * st_col.sum() / col.sum()
    wide = np.sort(line)[-TOP:].mean()
    long_ = np.sort(chain)[-TOP:].mean()
    sn = []
    for x, y, stop in pages:
        if stop.sum() >= 2:
            pts = np.c_[x[stop], y[stop]]
            sn.append(KDTree(pts).query(pts, k=2)[0][:, 1].mean())
    out = {
        "D1 nearest mark": float(np.mean(nn)),
        "D1 river pairs": float(np.mean(pair)),
        "D1 longest river": float(np.mean(chain)),
        "D1 straight line": float(np.mean(line)),
        "D1 straight line top pages": float(wide),
        "D1 longest river top pages": float(long_),
        "D1 torus peak": float(np.mean(fftp)),
        "D1 H1 loop": float(np.mean(h1)),
        "D1 H0 gap": float(np.mean(h0)),
        "D1 fold left-right": self_fold[0] / len(r),
        "D1 fold top-bottom": self_fold[1] / len(r),
        "D1 half turn": self_fold[2] / len(r),
        "D1 stack next page": float((same[near, near + 1] / size[near, near + 1]).mean()),
        "D1 stack mirrored": float((flipped[near, near + 1] / size[near, near + 1]).mean()),
        "D1 stack turned": float((turned[near, near + 1] / size[near, near + 1]).mean()),
        "D1 stack best pair": float(np.log((same / size)[off].max())),
        "D1 mirror best pair": float(np.log((flipped / size)[off].max())),
        "D1 column": float(np.log(((col[centre] - env[centre]) ** 2 / env[centre]).sum())),
        "D1 stop column": float(np.log(((st_col[centre] - e) ** 2 / np.maximum(e, 1e-9)).sum())),
        "D1 stop stack best pair": float(np.triu(st @ st.T, 1).max()),
        "D1 stop nearest": float(np.mean(sn)),
    }
    return out


@dataclass(frozen=True, slots=True)
class Stream:
    """Whole words per segment: lengths and whether a stop follows; the unsolved stream's gaps run across segments."""

    length: list[np.ndarray]
    stop: list[np.ndarray]


def parse_stream() -> Stream:
    """Return the unsolved word lengths and stops along the stream."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    length, stops = [], []
    for si, seg in enumerate(body.split("$")[:-1]):
        if si not in lp.UNSOLVED:
            continue
        ws, st, cur = [], [], 0
        for ch in seg:
            if ch in lp.IDX:
                cur += 1
            elif ch in "-.&§%" and cur:
                ws.append(cur)
                st.append(ch == ".")
                cur = 0
        if cur:
            ws.append(cur)
            st.append(False)
        length.append(np.array(ws))
        stops.append(np.array(st, bool))
    return Stream(length, stops)


def peak(v: np.ndarray) -> float:
    """Return the log ratio of the highest spectral peak to the mean."""
    p = np.abs(np.fft.rfft(v - v.mean())) ** 2
    return float(np.log(p[1:].max() / p[1:].mean()))


def stats_stream(st: Stream, *, order: list[np.ndarray] | None = None) -> dict[str, float]:
    """Return part D2: marks as a point set on the rune line, the helix read by the period peak, and word lengths."""
    idx = order or [np.arange(len(x)) for x in st.length]
    words = np.concatenate([x[i] for x, i in zip(st.length, idx, strict=True)])
    stop = np.concatenate([x[i] for x, i in zip(st.stop, idx, strict=True)])
    pos = np.cumsum(words) - 1
    line = np.zeros(pos[-1] + 1)
    line[pos] = 1
    stops = np.zeros(pos[-1] + 1)
    stops[pos[stop]] = 1
    w = (words - words.mean()) / words.std()
    return {
        "D2 mark period": peak(line),
        "D2 stop period": peak(stops),
        "D2 word-length period": peak(words.astype(float)),
        "D2 word lengths lag 1": float((w[1:] * w[:-1]).mean()),
        "D2 word lengths lag 2": float((w[2:] * w[:-2]).mean()),
        "D2 word lengths lag 3": float((w[3:] * w[:-3]).mean()),
        "D2 marks at prime places": float(Prime[pos].mean()),
        "D2 stops at prime places": float(Prime[pos[stop]].mean()),
    }


@dataclass(frozen=True, slots=True)
class Pixel:
    """Per page, single dots in reading order: offsets in px, ink, and the neighbouring runes (-1 where unlabelled)."""

    dy: list[np.ndarray]
    dx: list[np.ndarray]
    ink: list[np.ndarray]
    before: list[np.ndarray]
    after: list[np.ndarray]


def two_means(v: np.ndarray) -> float:
    """Between-class share of variance of the best split: the bimodality a binary channel would add."""
    s = np.sort(v)
    n = len(s)
    c = np.cumsum(s)
    k = np.arange(1, n)
    between = (c[:-1] ** 2 / k + (c[-1] - c[:-1]) ** 2 / (n - k)) - c[-1] ** 2 / n
    return float(between.max() / ((s - s.mean()) ** 2).sum())


def eta(v: np.ndarray, *, label: np.ndarray) -> float:
    """Return the share of variance a rune label explains."""
    ok = label >= 0
    x, y = v[ok] - v[ok].mean(), label[ok]
    return float((np.bincount(y, x, lp.N) ** 2 / np.maximum(np.bincount(y, minlength=lp.N), 1)).sum() / (x**2).sum())


def stats_pixel(p: Pixel, *, dy: np.ndarray, dx: np.ndarray, ink: np.ndarray) -> dict[str, float]:
    """Return part D3 on concatenated offsets; page means are taken out so a page's scan shift reads as nothing."""
    before, after = np.concatenate(p.before), np.concatenate(p.after)
    out = {}
    for name, v in (("height", dy), ("sideways", dx), ("ink", ink)):
        z = (v - v.mean()) / v.std()
        out[f"D3 {name} lag 1"] = float((z[1:] * z[:-1]).mean())
        out[f"D3 {name} by rune before"] = eta(v, label=before)
        out[f"D3 {name} by rune after"] = eta(v, label=after)
    out["D3 height two modes"] = two_means(dy)
    out["D3 ink two modes"] = two_means(ink)
    return out


def demeaned(xs: list[np.ndarray]) -> np.ndarray:
    """Return the concatenation of the demeaned arrays."""
    return np.concatenate([x - x.mean() for x in xs])


def pixel_null(rng: np.random.Generator, *, p: Pixel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle whole dots inside pages, so a dot keeps its joint offsets; the mode statistics use a normal draw."""
    perm = [rng.permutation(len(x)) for x in p.dy]
    return (
        demeaned([x[i] for x, i in zip(p.dy, perm, strict=True)]),
        demeaned([x[i] for x, i in zip(p.dx, perm, strict=True)]),
        demeaned([x[i] for x, i in zip(p.ink, perm, strict=True)]),
    )


def pixel_row(rng: np.random.Generator, *, p: Pixel) -> dict[str, float]:
    """Return the D3 statistics of one pixel null draw."""
    a, b, c = pixel_null(rng, p=p)
    out = stats_pixel(p, dy=a, dx=b, ink=c)
    out["D3 height two modes"] = two_means(rng.normal(0, a.std(), len(a)))
    out["D3 ink two modes"] = two_means(rng.normal(0, c.std(), len(c)))
    return out


def real_pixel(p: Pixel) -> dict[str, float]:
    """Return the D3 statistics of the real pixel offsets."""
    return stats_pixel(p, dy=demeaned(p.dy), dx=demeaned(p.dx), ink=demeaned(p.ink))


def job(args: tuple) -> list[dict[str, float]]:
    """Return the null rows of one worker chunk."""
    seed, n, kind, data = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if kind == "D1":
            out.append(stats_page(shuffled(rng, data)))
        elif kind == "D2":
            out.append(stats_stream(data, order=[rng.permutation(len(x)) for x in data.length]))
        else:
            out.append(pixel_row(rng, p=data))
    return out


def rows(kind: str, data, n: int, seed: int) -> tuple[list[str], np.ndarray]:
    """Return the statistic names and null rows computed over the process pool."""
    with ProcessPoolExecutor(max_workers=12) as pool:
        got = [r for rs in pool.map(job, [(seed + i, n // CHUNKS, kind, data) for i in range(CHUNKS)]) for r in rs]
    keys = list(got[0])
    return keys, np.array([[r[k] for k in keys] for r in got])


def fit(keys: list[str], arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the null mean, spread and threshold line of the statistics."""
    half = len(arr) // 2
    mu, sd = arr[:half].mean(axis=0), arr[:half].std(axis=0, ddof=1)
    bad = [k for k, s in zip(keys, sd, strict=True) if not (np.isfinite(s) and s > 0)]
    if bad:
        raise SystemExit(f"constant or undefined under the null: {bad}")
    return mu, sd, float(np.quantile(np.abs((arr[half:] - mu) / sd).max(axis=1), Q))


def save(name: str, keys: list[str], arr: np.ndarray) -> None:
    """Save a null table as compressed arrays."""
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", keys=np.array(keys), arr=arr)


def load(name: str) -> tuple[list[str], np.ndarray]:
    """Return the statistic names and null table saved under a name."""
    z = np.load(OUT / f"{name}.npz")
    return z["keys"].tolist(), z["arr"]


def page_groups() -> tuple[np.ndarray, dict, set[int]]:
    """Pair image rows with master lines; return pages, row labels and unsolved images (image = master page + 2)."""
    pages = np.load(OUT / "pages.npy", allow_pickle=True)
    text = d.MASTER.read_text(encoding="utf-8").split("Page     : %", 1)[1]
    ml = [
        (pi, [d.IDX[c] for c in ln if c in d.IDX])
        for pi, pg in enumerate(text.split("%"))
        for ln in pg.split("/")
        if any(c in d.IDX for c in ln)
    ]
    il = [(i, r) for i, p in enumerate(pages) for r in range(len(p["rows"]))]
    pairs = d.align([len(pages[i]["rows"][r]["boxes"]) for i, r in il], b=[len(m[1]) for m in ml])
    label = {}
    for a, b in pairs:
        i, r = il[a]
        if len(pages[i]["rows"][r]["boxes"]) == len(ml[b][1]):
            label[(i, r)] = ml[b][1]
    return pages, label, {int(p) + 2 for p in np.unique(s1.unsolved()[1].page)}


def build(pages: np.ndarray, *, keep: list[int]) -> Layout:
    """Return the row layout of the chosen pages."""
    return [[make_row(r) for r in pages[i]["rows"]] for i in keep if len(pages[i]["rows"]) >= 4]


def build_pixel(pages: np.ndarray, *, label: dict, keep: list[int]) -> Pixel:
    """Return the pixel offsets of the chosen pages."""
    dy, dx, ink, before, after = [], [], [], [], []
    for i in keep:
        a, b, c, e, f = [], [], [], [], []
        for ri, r in enumerate(pages[i]["rows"]):
            box, lab = r["boxes"], label.get((i, ri))
            right = np.array([q[3] for q in box], float)
            for m in r["marks"]:
                g = int((right <= m[0]).sum()) - 1
                if m[5] != 1 or g < 0 or g >= len(box) - 1:
                    continue
                a.append(m[1] - (r["top"] + r["bot"]) / 2)
                b.append(m[0] - (box[g][3] + box[g + 1][2]) / 2)
                c.append(m[4])
                e.append(lab[g] if lab else -1)
                f.append(lab[g + 1] if lab else -1)
        if len(a) >= 8:
            dy.append(np.array(a))
            dx.append(np.array(b))
            ink.append(np.array(c, float))
            before.append(np.array(e))
            after.append(np.array(f))
    return Pixel(dy, dx, ink, before, after)


def english_layout(lay: Layout, *, rng: np.random.Generator) -> tuple[Layout, list[int]]:
    """Set English words on the real rows' rune counts and ends, with an average rune width and stops at random."""
    words = [len(w) for w in english()]
    at, out = 0, []
    for page in lay:
        rows_ = []
        for r in page:
            total = r.w.sum() + r.s.sum()
            room, w, left = int(total / (RUNE_PX + 4)), [], 0
            k = 0
            while left < room:
                k = words[at]
                at += 1
                w.append(k)
                left += k
            w = np.array([*w[:-1], max(1, k - (left - room))], float) * RUNE_PX
            n = len(w) - 1
            s = np.full(n, GAP_PX)
            rows_.append(
                replace(
                    r,
                    w=w,
                    s=s,
                    o=np.full(n, GAP_PX / 2),
                    stop=rng.random(n) < STOP_SHARE,
                    fixed_x=np.zeros(0),
                    fixed_stop=np.zeros(0, bool),
                )
            )
        out.append(rows_)
    return out, words


def english_stream(st: Stream, *, words: list[int], rng: np.random.Generator) -> Stream:
    """Return a stream with English word lengths and random stops."""
    length, stops, at = [], [], 0
    for x in st.length:
        length.append(np.array(words[at : at + len(x)]))
        stops.append(rng.random(len(x)) < STOP_SHARE)
        at += len(x)
    return Stream(length, stops)


def arrange(page: list[Row], *, cost: Callable, share: float, rng: np.random.Generator) -> list:
    """Reorder a share of rows to the cheapest of TRIES orders, the most an encoder could get from a row."""
    orders = []
    for r in page:
        k = len(r.s) - 1
        if k < 2 or rng.random() > share:
            orders.append(None)
            continue
        tries = [rng.permutation(k) for _ in range(TRIES)]
        orders.append(tries[int(np.argmin([cost(typeset(r, order=o)[0], r.y) for o in tries]))])
    return orders


def nearest(x: np.ndarray, *, target: np.ndarray) -> float:
    """Return the smallest distance from the values to a target set."""
    return float(np.abs(x[:, None] - target[None, :]).min(initial=1e9))


def page_cost(kind: str, *, x0: float, slope: float, cy: float, prev: tuple | None) -> Callable:
    """Return the cost of a row's mark places for one plant kind; prev is the page before, for stacked plants."""

    def cost(x: np.ndarray, y: float) -> float:
        if kind == "vertical line":
            return nearest(x, target=np.array([x0]))
        if kind == "slanted line":
            return nearest(x, target=np.array([x0 + slope * (y - cy)]))
        if kind == "circle":
            h = max(0.0, 700**2 - (y - cy) ** 2) ** 0.5
            return nearest(x, target=np.array([x0 - h, x0 + h]))
        if kind == "lattice":
            return float(np.abs((x + 120) % 240 - 120).mean())
        if kind == "mirror fold":
            return float(np.abs(x[:, None] - (WIDTH - x)[None, :]).min(axis=1).mean())
        if prev is None:
            return 0.0
        t = prev[0][np.abs(prev[1] - y) < BIN_Y / 2]
        t = WIDTH - t if kind == "mirrored next page" else t
        if not len(t) or not len(x):
            return 0.0
        return float(np.abs(x[:, None] - t[None, :]).min(axis=1).mean())

    return cost


def page_plant(kind: str, *, lay: Layout, rng: np.random.Generator) -> list:
    """Return the pages with a planted geometric structure."""
    out, prev = [], None
    share = 0.5 if kind.endswith(" half") else 1.0
    kind = kind.removesuffix(" half")
    for page in lay:
        x0, slope = rng.uniform(500, 1900), rng.uniform(-0.5, 0.5)
        cost = page_cost(kind, x0=x0, slope=slope, cy=float(np.mean([r.y for r in page])), prev=prev)
        prev = flat(page, arrange(page, cost=cost, share=share, rng=rng))
        out.append(prev)
    return out


PAGE_PLANTS = (
    "vertical line",
    "vertical line half",
    "slanted line",
    "slanted line half",
    "circle",
    "circle half",
    "lattice",
    "lattice half",
    "next page",
    "mirrored next page",
    "mirror fold",
)


def stream_plant(kind: str, *, st: Stream, rng: np.random.Generator) -> list[np.ndarray]:
    """Greedy word order landing marks on a target set: multiples of 37, or primes, whenever a nearby word allows."""
    out, base = [], 0
    for x in st.length:
        left = list(rng.permutation(len(x)))
        chosen, at = [], base
        while left:
            look = left[:30]
            hit = None
            for j in look:
                end = at + int(x[j]) - 1
                if (kind == "period 37" and end % 37 == 0) or (kind == "primes" and Prime[end]):
                    hit = j
                    break
            j = left[0] if hit is None else hit
            left.remove(j)
            chosen.append(j)
            at += int(x[j])
        out.append(np.array(chosen))
        base = at
    return out


def plant_pixel(p: Pixel, *, kind: str, rng: np.random.Generator) -> Pixel:
    """Add a binary channel of one or two px to dots' height; markov bits repeat with 0.75, so lag 1 can see them."""
    delta = 2.0 if kind.endswith("2 px") else 1.0
    out = []
    for v in p.dy:
        bits = rng.integers(0, 2, len(v)) if kind.startswith("random") else np.cumsum(rng.random(len(v)) > 0.75) % 2
        out.append(v + delta * (2 * bits - 1))
    return replace(p, dy=out)


PIXEL_PLANTS = ("random bits 1 px", "random bits 2 px", "markov bits 1 px", "markov bits 2 px")


def show(keys: list[str], *, z: np.ndarray, line: float) -> list[str]:
    """Print and return the statistics whose z passes the line."""
    print(f"line |z| > {line:.2f} over {len(keys)} statistics", flush=True)
    hits = []
    for k, v in zip(keys, z, strict=True):
        over = abs(v) > line
        hits += [k] if over else []
        print(f"  {v:+7.2f}  {k}{'  DEPARTURE' if over else ''}", flush=True)
    return hits


def plain(lay: Layout) -> list:
    """Return the pages typeset in written order."""
    return [flat(p, [None] * len(p)) for p in lay]


def score(name: str, kind: str, data, obs: dict, n: int, seed: int) -> None:
    """Save a null table and print the z of the observed statistics."""
    keys, arr = rows(kind, data, n, seed)
    save(name, keys, arr)
    mu, sd, line = fit(keys, arr)
    print(f"== {name}: {len(arr)} nulls", flush=True)
    show(keys, z=(np.array([obs[k] for k in keys]) - mu) / sd, line=line)


def main() -> None:
    """Run the STAGE env step, default time."""
    stage = os.environ.get("STAGE", "time")
    pages, label, un = page_groups()
    uns = sorted(un)
    sol = [i for i in range(len(pages)) if i not in un]
    lay_u, lay_s = build(pages, keep=uns), build(pages, keep=sol)
    px_u, px_s = build_pixel(pages, label=label, keep=uns), build_pixel(pages, label=label, keep=sol)
    st = parse_stream()
    print(
        f"python {sys.version.split()[0]}; stage {stage}; q {Q:.5f}; pages unsolved {len(lay_u)}, solved {len(lay_s)}; "
        f"dots {sum(map(len, px_u.dy))} and {sum(map(len, px_s.dy))}; words {sum(map(len, st.length))}",
        flush=True,
    )
    rng = np.random.default_rng(515)
    eng, words = english_layout(lay_u, rng=rng)
    eng_st = english_stream(st, words=words, rng=rng)
    if stage == "time":
        for name, f in (
            ("D1", lambda: stats_page(shuffled(rng, lay_s))),
            ("D2", lambda: stats_stream(eng_st, order=[rng.permutation(len(x)) for x in eng_st.length])),
            ("D3", lambda: pixel_row(rng, p=px_s)),
        ):
            t0 = time.perf_counter()
            for _ in range(5):
                f()
            print(f"{name}: {(time.perf_counter() - t0) / 5:.3f} s per text", flush=True)
    elif stage == "controls":
        score("solved D1", "D1", lay_s, stats_page(plain(lay_s)), NULLS, 1000)
        score("english D1", "D1", eng, stats_page(plain(eng)), NULLS, 2000)
        score("english D2", "D2", eng_st, stats_stream(eng_st), NULLS, 3000)
        score("solved D3", "D3", px_s, real_pixel(px_s), NULLS, 4000)
    elif stage == "plants":
        for name, kind, kinds in (
            ("english D1", "page", PAGE_PLANTS),
            ("english D2", "stream", ("period 37", "primes")),
            ("solved D3", "pixel", PIXEL_PLANTS),
        ):
            keys, arr = load(name)
            mu, sd, line = fit(keys, arr)
            for k in kinds:
                with ProcessPoolExecutor(max_workers=12) as pool:
                    got = list(pool.map(plant_job, [(kind, k, s) for s in range(PLANTS)]))
                z = (np.array([[r[q] for q in keys] for r in got]) - mu) / sd
                count = (np.abs(z) > line).sum(axis=0)
                top = np.argsort(-count)[:4]
                big = np.argsort(-np.abs(z.mean(axis=0)))[:3]
                strongest = "; ".join(f"{keys[i]} mean z {z[:, i].mean():+.1f}" for i in big)
                print(
                    f"{k}: " + "; ".join(f"{keys[i]} {count[i]}" for i in top if count[i]) + f" | {strongest}",
                    flush=True,
                )
    elif stage == "extend":
        part = os.environ["PART"]
        data = {"D1": (lay_u, stats_page(plain(lay_u))), "D2": (st, stats_stream(st)), "D3": (px_u, real_pixel(px_u))}
        score(f"real {part} extended", part, data[part][0], data[part][1], EXTENDED, 8000)
    elif stage == "real":
        score("real D1", "D1", lay_u, stats_page(plain(lay_u)), NULLS, 5000)
        score("real D2", "D2", st, stats_stream(st), NULLS, 6000)
        score("real D3", "D3", px_u, real_pixel(px_u), NULLS, 7000)


def plant_job(args: tuple) -> dict[str, float]:
    """Return the statistics of one planted control."""
    kind, name, seed = args
    pages, label, un = page_groups()
    uns = sorted(un)
    rng = np.random.default_rng(515)
    eng, words = english_layout(build(pages, keep=uns), rng=rng)
    r = np.random.default_rng(9000 + seed)
    if kind == "page":
        return stats_page(page_plant(name, lay=eng, rng=r))
    if kind == "stream":
        st = english_stream(parse_stream(), words=words, rng=rng)
        return stats_stream(st, order=stream_plant(name, st=st, rng=r))
    px = build_pixel(pages, label=label, keep=[i for i in range(len(pages)) if i not in un])
    return real_pixel(plant_pixel(px, kind=name, rng=r))


if __name__ == "__main__":
    main()
