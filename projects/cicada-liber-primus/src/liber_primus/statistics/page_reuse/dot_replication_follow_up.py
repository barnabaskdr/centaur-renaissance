"""Round #515's follow-up on D3: the committed odd and even page replication, then where the flagged offsets sit: dot
height, ink and sideways offset by page and row. CLEAN=1 runs the post-hoc check: strays out, shuffles inside rows.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.page_reuse.dot_replication_follow_up
"""

import os
import sys
from collections import Counter

import numpy as np

from liber_primus.statistics.shared_machinery import dot_geometry_battery as b


def part(p: b.Pixel, keep: list[int]) -> b.Pixel:
    """Return the pixel measures kept at the given indices."""
    return b.Pixel(*[[x[i] for i in keep] for x in (p.dy, p.dx, p.ink, p.before, p.after)])


def dots(pages: np.ndarray, label: dict, keep: list[int]) -> dict[str, np.ndarray]:
    """Return every clean single dot in reading order: row id, height, sideways offset, ink, box and rune before."""
    out = []
    for i in keep:
        for ri, r in enumerate(pages[i]["rows"]):
            right = np.array([q[3] for q in r["boxes"]], float)
            lab = label.get((i, ri))
            for m in r["marks"]:
                g = int((right <= m[0]).sum()) - 1
                dy = m[1] - (r["top"] + r["bot"]) / 2
                dx = m[0] - (r["boxes"][g][3] + r["boxes"][g + 1][2]) / 2 if 0 <= g < len(r["boxes"]) - 1 else 99.0
                if m[5] == 1 and abs(dy) <= 3 and abs(dx) <= 10 and m[4] <= 130:
                    out.append((i * 100 + ri, dy, dx, m[4], m[2], m[3], lab[g] if lab else -1))
    a = np.array(out, float)
    return dict(zip(("row", "dy", "dx", "ink", "w", "h", "before"), a.T, strict=True))


def row_lag(v: np.ndarray, *, row: np.ndarray) -> float:
    """Return the within-row lag-1 autocorrelation of a measure."""
    same = row[1:] == row[:-1]
    z = v - v.mean()
    return float((z[1:][same] * z[:-1][same]).sum() / (z**2).sum())


def clean(name: str, t: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    """Run the post-hoc check with strays removed and shuffles inside rows."""
    print(f"== {name}: {len(t['dy'])} clean dots in {len(np.unique(t['row']))} rows", flush=True)
    print(
        " width x height:",
        Counter(zip(t["w"].astype(int).tolist(), t["h"].astype(int).tolist(), strict=False)).most_common(8),
    )
    print(" height:", Counter(t["dy"].round(2).tolist()).most_common(6))
    print(" ink:", Counter(t["ink"].astype(int).tolist()).most_common(6))
    groups = [np.flatnonzero(t["row"] == r) for r in np.unique(t["row"])]
    print(f" share of rows with one height: {np.mean([len(set(t['dy'][g])) == 1 for g in groups]):.4f}")
    centred = {
        k: t[k] - np.repeat([t[k][g].mean() for g in groups], [len(g) for g in groups]) for k in ("dy", "dx", "ink")
    }
    for k, v in centred.items():
        obs = [row_lag(v, row=t["row"]), b.eta(v, label=t["before"].astype(int))]
        rows_ = []
        for _ in range(2000):
            w = v.copy()
            for g in groups:
                w[g] = rng.permutation(v[g])
            rows_.append([row_lag(w, row=t["row"]), b.eta(w, label=t["before"].astype(int))])
        n = np.array(rows_)
        z = (np.array(obs) - n.mean(axis=0)) / n.std(axis=0, ddof=1)
        print(
            f" {k}: sd inside rows {v.std():.3f}; lag 1 inside rows z {z[0]:+.2f}; by rune before z {z[1]:+.2f}",
            flush=True,
        )


def main() -> None:
    """Replicate odd and even pages and place flagged offsets by page and row; CLEAN=1 runs the check."""
    pages, label, un = b.page_groups()
    uns = sorted(un)
    sol = [i for i in range(len(pages)) if i not in un]
    if os.environ.get("CLEAN"):
        rng = np.random.default_rng(5151)
        clean("unsolved", dots(pages, label, uns), rng)
        clean("solved", dots(pages, label, sol), rng)
        return
    px_u, px_s = b.build_pixel(pages, label=label, keep=uns), b.build_pixel(pages, label=label, keep=sol)
    print(f"python {sys.version.split()[0]}; unsolved pages {len(px_u.dy)}, solved pages {len(px_s.dy)}", flush=True)
    flagged = (
        "D3 height lag 1",
        "D3 sideways by rune before",
        "D3 ink lag 1",
        "D3 height two modes",
        "D3 ink two modes",
    )
    n = len(px_u.dy)
    for name, keep in (("odd pages", list(range(1, n, 2))), ("even pages", list(range(0, n, 2)))):
        p = part(px_u, keep)
        keys, arr = b.rows("D3", p, b.NULLS, 9100 + keep[0])
        mu, sd, _ = b.fit(keys, arr)
        obs = b.real_pixel(p)
        print(name, "; ".join(f"{k[3:]} {(obs[k] - mu[keys.index(k)]) / sd[keys.index(k)]:+.2f}" for k in flagged))
    for name, p in (("unsolved", px_u), ("solved", px_s)):
        print(f"== {name}", flush=True)
        print(" page, dots, height sd, median; ink median, sd; sideways sd")
        for i in range(len(p.dy)):
            a, c, e = p.dy[i], p.ink[i], p.dx[i]
            print(
                f"  {i:3d} {len(a):4d}  {a.std():5.2f} {np.median(a):7.2f}   {np.median(c):6.1f} {c.std():6.1f}"
                f"   {e.std():5.2f}"
            )
        all_y = np.concatenate(p.dy)
        hist = np.histogram(all_y, bins=np.arange(np.floor(all_y.min()), np.ceil(all_y.max()) + 1, 1.0))
        print(" height histogram:", list(zip(hist[1][:-1].astype(int).tolist(), hist[0].tolist(), strict=True)))
        all_i = np.concatenate(p.ink)
        hist = np.histogram(all_i, bins=np.arange(0, all_i.max() + 25, 25))
        print(" ink histogram:", list(zip(hist[1][:-1].astype(int).tolist(), hist[0].tolist(), strict=True)))


if __name__ == "__main__":
    main()
