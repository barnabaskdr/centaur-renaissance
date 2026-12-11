"""Post-hoc checks the 2026-11-29 cold read of note.md asked for, none preregistered: eruption-year windows, drift
and overlap variants, reach on a subset calibrated against Zerefos's R/G, painter-level and eruption-stratified tests
in their table, their painters here, and the classifier's colour pull.
Arguments: windows|drift|power|zerefos|selection|classifier|intervals|strata|veils   (from the probe folder)"""

import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

from painted_skies.eruptions.pooled_eruptions import EVENTS, contrasts
from painted_skies.eruptions.sunset_colour import CUT, perm_p, stat
from painted_skies.eruptions.within_painter import flip_p, load
from painted_skies.measure.sunset_classifier import OUT

RES = Path("out")
SEED, REPS = 20261130, 2000
YEAR = {"Laki 1783": 1783, "Tambora 1815": 1815, "Cosigüina 1835": 1835, "Krakatau 1883": 1883,
        "Santa María 1902": 1902, "Katmai 1912": 1912}  # fmt: skip


def _sunset_p() -> dict[str, float]:
    p = {}
    for f in [OUT / "scores.jsonl", *sorted(OUT.glob("scores-*.jsonl"))]:
        for r in f.read_text().splitlines():
            row = json.loads(r)
            p[row["q"]] = row["p"]
    return p


def _sunsets(data: dict, *, sp: dict[str, float]) -> list[tuple[int, float]]:
    return [(y, r["lrg"]) for q, (y, _, r) in data.items() if sp.get(q, 0) >= CUT]


def _groups(rows: list[tuple[int, float]], *, events: dict) -> list[tuple[np.ndarray, int]]:
    out = []
    for before, after, _ in events.values():
        b = [v for y, v in rows if before[0] <= y <= before[1]]
        a = [v for y, v in rows if after[0] <= y <= after[1]]
        if a and b:
            out.append((np.array(a + b), len(a)))
    return out


def _pooled(data: dict, *, events: dict) -> str:
    d = np.concatenate([contrasts(data=data, before=b, after=a, placebo=p, shift=0) for b, a, p in events.values()])
    return f"{len(d)} pairs, contrast {d.mean():+.4f}, one-sided p {flip_p(d=d, sign=1):.4f}"


def _table() -> list[tuple[str, int, float]]:
    return [(r["painter"], int(r["year"]), float(np.log(float(r["rg"]))))
            for r in csv.DictReader((RES / "zerefos/table_b1.csv").open())]  # fmt: skip


def windows() -> None:
    """Rerun the three after-minus-before tests with after windows that include the eruption year."""
    ev = {k: (b, (YEAR[k], a[1]), p) for k, (b, a, p) in EVENTS.items()}
    data = load()
    print(f"all landscapes, painter drift cancelled: {_pooled(data=data, events=ev)}")
    sp = _sunset_p()
    sun = [(y, r["lrg"]) for q, (y, _, r) in data.items() if sp.get(q, 0) >= CUT]
    g = _groups(rows=sun, events=ev)
    print(f"sunset skies: {sum(k for _, k in g)} after, {stat(g):+.4f}, one-sided p {perm_p(g):.4f}")
    g = _groups(rows=[(y, v) for _, y, v in _table()], events=ev)
    print(f"Zerefos Table B1: {sum(k for _, k in g)} after, {stat(g):+.4f}, one-sided p {perm_p(g):.4f}")


def _trend(data: dict, *, before: tuple, after: tuple, placebo: tuple) -> np.ndarray:
    g: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    for y, c, r in data.values():
        for w, (lo, hi) in (("b", before), ("a", after), ("p", placebo)):
            if lo <= y <= hi:
                g[c].append((y, r["lrg"], w))
    out = []
    for rows in g.values():
        fit = [(y, v) for y, v, w in rows if w != "a"]
        aft = [(y, v) for y, v, w in rows if w == "a"]
        if aft and {w for *_, w in rows} == {"a", "b", "p"} and len({y for y, _ in fit}) > 1:
            k, c = np.polyfit(*zip(*fit, strict=False), deg=1)
            out.append(np.mean([v - (k * y + c) for y, v in aft]))
    return np.array(out)


def drift() -> None:
    """Print the pooled painter test under other drift models, without overlapping eruptions, and by painter output."""
    data = load()
    print(f"frozen (before and placebo averaged): {_pooled(data=data, events=EVENTS)}")
    for name, pick in (("before window only", lambda b, p: (b, b)), ("placebo window only", lambda b, p: (p, p))):
        ev = {k: (pick(b, p)[0], a, pick(b, p)[1]) for k, (b, a, p) in EVENTS.items()}
        print(f"{name}: {_pooled(data=data, events=ev)}")
    d = np.concatenate([_trend(data, before=b, after=a, placebo=p) for b, a, p in EVENTS.values()])
    print(f"linear trend per painter through before and placebo: {len(d)} pairs, residual {d.mean():+.4f}, "
          f"one-sided p {flip_p(d=d, sign=1):.4f}")  # fmt: skip
    for drop in ("Santa María 1902", "Katmai 1912"):
        ev = {k: v for k, v in EVENTS.items() if k != drop}
        print(f"without {drop}: {_pooled(data=data, events=ev)}")
    count: dict[str, int] = defaultdict(int)
    for _, c, _ in data.values():
        count[c] += 1
    med = int(np.median([count[c] for c in count]))
    print(f"median paintings per painter in the sample {med}")
    for name, keep in (("painters with at most 20 paintings", lambda n: n <= 20), ("more than 20", lambda n: n > 20)):
        sub = {q: v for q, v in data.items() if keep(count[v[1]])}
        print(f"{name}: {_pooled(data=sub, events=EVENTS)}")


def power() -> None:
    """Print the measure's slope against Zerefos's R/G, and reach when only part of the after skies shift."""
    z = [json.loads(ln) for ln in (RES / "zerefos_sky.jsonl").read_text().splitlines()]
    z = [(np.log(r["rg"]), r["lrg"]) for r in z if "lrg" in r]
    x, y = np.array([a for a, _ in z]), np.array([b for _, b in z])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(REPS):
        i = rng.integers(0, len(x), len(x))
        boot.append(np.polyfit(x[i], y[i], 1)[0])
    k = np.polyfit(x, y, 1)[0]
    print(f"{len(z)} Tate paintings: this measure = {k:.2f} x their log R/G (95% {np.percentile(boot, 2.5):.2f}-"
          f"{np.percentile(boot, 97.5):.2f}); their +0.17 is {0.17 * k:+.3f} here")  # fmt: skip
    data = load()
    after = [a for _, a, _ in EVENTS.values()]
    keys = [q for q, (yr, _, _) in data.items() if any(lo <= yr <= hi for lo, hi in after)]
    for frac in (0.25, 0.5):
        for shift in (0.02, 0.05, 0.1):
            ps = []
            for _ in range(50):
                hit = set(rng.choice(keys, int(frac * len(keys)), replace=False))
                sub = {q: (yr, c, {**r, "lrg": r["lrg"] + shift * (q in hit)}) for q, (yr, c, r) in data.items()}
                d = np.concatenate([contrasts(data=sub, before=b, after=a, placebo=p, shift=0)
                                    for b, a, p in EVENTS.values()])  # fmt: skip
                ps.append(flip_p(d=d, sign=1))
            print(f"  +{shift} on a random {frac:.0%} of after-window paintings: median p {np.median(ps):.3f}, "
                  f"share under 0.05 {np.mean(np.array(ps) < 0.05):.2f}")  # fmt: skip


def zerefos() -> None:
    """Print Table B1's after-minus-before with painters, not paintings, as the unit."""
    t = _table()
    units = []  # (eruption, painter, after?, mean log R/G)
    for name, (before, after, _) in EVENTS.items():
        for w, (lo, hi) in ((False, before), (True, after)):
            by: dict[str, list[float]] = defaultdict(list)
            for p, yr, v in t:
                if lo <= yr <= hi:
                    by[p].append(v)
            units += [(name, p, w, float(np.mean(v))) for p, v in by.items()]

    def diff(u: list) -> float:
        a, b = [v for *_, w, v in u if w], [v for *_, w, v in u if not w]
        return float(np.mean(a) - np.mean(b))

    obs = diff(units)
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(10000):
        perm = []
        for name in EVENTS:
            e = [u for u in units if u[0] == name]
            flags = rng.permutation([u[2] for u in e])
            perm += [(u[0], u[1], f, u[3]) for u, f in zip(e, flags, strict=False)]
        null.append(diff(perm))
    na = sum(u[2] for u in units)
    print(f"painter units: {na} after, {len(units) - na} before; painter-mean after minus before {obs:+.4f}, "
          f"painter-label permutation one-sided p {np.mean(np.array(null) >= obs):.4f}")  # fmt: skip
    painters = sorted({u[1] for u in units})
    loo = {p: diff([u for u in units if u[1] != p]) for p in painters if any(u[1] == p and u[2] for u in units)}
    lo, hi = min(loo, key=lambda k: loo[k]), max(loo, key=lambda k: loo[k])
    print(f"leave one after-window painter out: {loo[lo]:+.4f} (without {lo}) to {loo[hi]:+.4f} (without {hi})")
    n_after: dict[str, int] = defaultdict(int)
    for p, yr, _ in t:
        n_after[p] += any(lo <= yr <= hi for _, (lo, hi), _ in EVENTS.values())
    top = sorted(n_after, key=lambda p: -n_after[p])[:2]
    print(f"without {', '.join(top)}: {diff([u for u in units if u[1] not in top]):+.4f}")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(sorted(re.sub(r"[^a-z ]", "", s.replace(",", " ")).split()))


def _their_landscapes() -> tuple[set[str], set[str], dict]:
    labels = json.loads((RES / "creator_labels.json").read_text())
    idx: dict[str, set[str]] = defaultdict(set)
    for q, names in labels.items():
        for n in names:
            idx[_norm(n)].add(q)
    theirs = {r[0] for r in _table()}
    qs = {q for p in theirs for q in idx.get(_norm(p), ())}
    return theirs, qs, {k: v for k, v in load().items() if v[1] in qs}


def selection() -> None:
    """Run Zerefos et al.'s own painters' Wikidata landscapes through this pipeline, all skies and sunset skies."""
    theirs, qs, data = _their_landscapes()
    print(f"{len(theirs)} Table B1 painters, {len(qs)} matched to a Wikidata creator by name; "
          f"{len(data)} of their landscapes measured, by {len({v[1] for v in data.values()})} painters")  # fmt: skip
    sp = _sunset_p()
    for name, rows in (("all their landscapes", [(y, r["lrg"]) for y, _, r in data.values()]),
                       ("their sunset skies", _sunsets(data=data, sp=sp))):  # fmt: skip
        g = _groups(rows=rows, events=EVENTS)
        if g:
            print(f"{name}: {sum(k for _, k in g)} after, {sum(len(v) - k for v, k in g)} before, "
                  f"after minus before {stat(g):+.4f}, one-sided p {perm_p(g):.4f}")  # fmt: skip
    print(f"painter drift cancelled: {_pooled(data=data, events=EVENTS)}")


def classifier() -> None:
    """Print how strongly the sunset score follows sky colour, by period, and the sunset share by period."""
    data, sp = load(), _sunset_p()
    rows = [(y, r["lrg"], sp[q]) for q, (y, _, r) in data.items() if q in sp]
    for lo, hi in ((1773, 1798), (1805, 1850), (1873, 1898), (1899, 1924)):
        sel = [(v, p) for y, v, p in rows if lo <= y <= hi]
        rho, _ = spearmanr([v for v, _ in sel], [p for _, p in sel])
        cut = [v for v, p in sel if p >= CUT]
        print(f"{lo}-{hi}: {len(sel)} skies, Spearman score vs log R/G {rho:+.2f}; {len(cut)} sunsets "
              f"({len(cut) / len(sel):.1%}), their median log R/G {np.median(cut):+.3f} "
              f"against {np.median([v for v, _ in sel]):+.3f}")  # fmt: skip
    _, p = fisher_exact([[18, 122 - 18], [51, 332 - 51]], alternative="greater")
    print(
        f"Tambora share, probe.md counts (18 of 122 in 1816-1818 against 51 of 332 in 1805-1814): "
        f"one-sided Fisher p {p:.2f}"
    )


def _boot(x: np.ndarray, *, rng: np.random.Generator) -> tuple[float, float]:
    b = [rng.choice(x, len(x)).mean() for _ in range(REPS)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _strat(gs: list[tuple[np.ndarray, int]]) -> float:
    return float(sum(k * (v[:k].mean() - v[k:].mean()) for v, k in gs) / sum(k for _, k in gs))


def intervals() -> None:
    """Write Figure 1b's estimates with bootstrap 95% intervals, set rows eruption-stratified, Table B1's rescaled."""
    rng, data, rows = np.random.default_rng(SEED), load(), []
    pooled = []
    for name, (b, a, p) in EVENTS.items():
        d = contrasts(data=data, before=b, after=a, placebo=p, shift=0)
        pooled.append(d)
        rows.append((f"{name} ({len(d)} painters)", d.mean(), *_boot(d, rng=rng)))
    d = np.concatenate(pooled)
    rows.append((f"All pooled ({len(d)} pairs)", d.mean(), *_boot(d, rng=rng)))
    sp, theirs = _sunset_p(), _their_landscapes()[2]
    for label, src, k in (("Sunset skies", _sunsets(data=data, sp=sp), 1.0),
                          ("Their painters' landscapes", [(y, r["lrg"]) for y, _, r in theirs.values()], 1.0),
                          ("Zerefos et al., x 0.80", [(y, v) for _, y, v in _table()], 0.80)):  # fmt: skip
        g = _groups(rows=src, events=EVENTS)
        boot = [_strat([(np.concatenate([rng.choice(v[:n], n), rng.choice(v[n:], len(v) - n)]), n) for v, n in g])
                for _ in range(REPS)]  # fmt: skip
        rows.append((f"{label} ({sum(n for _, n in g)} after, stratified)", k * _strat(g), k * np.percentile(boot, 2.5),
                     k * np.percentile(boot, 97.5)))  # fmt: skip
    with (RES / "intervals.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["label", "est", "lo", "hi"])
        for r in rows:
            w.writerow([r[0], *(f"{v:.4f}" for v in r[1:])])
            print(f"{r[0]}: {r[1]:+.4f} ({r[2]:+.4f} to {r[3]:+.4f})")


def strata() -> None:
    """Print pooled and eruption-stratified after-minus-before, with the shuffle null's mean, for each set."""
    sp, rng = _sunset_p(), np.random.default_rng(SEED)
    theirs = [(y, r["lrg"]) for y, _, r in _their_landscapes()[2].values()]

    for label, src in (("Zerefos Table B1", [(y, v) for _, y, v in _table()]),
                       ("Sunset skies", _sunsets(data=load(), sp=sp)),
                       ("Their painters' landscapes", theirs)):  # fmt: skip
        g = _groups(rows=src, events=EVENTS)
        for v, k in g:
            print(f"{label}: {k} after, {len(v) - k} before, after minus before {v[:k].mean() - v[k:].mean():+.4f}")
        perms = [[(rng.permutation(v), k) for v, k in g] for _ in range(10000)]
        pooled, null_p = stat(g), np.array([stat(x) for x in perms])
        st, null_s = _strat(g), np.array([_strat(x) for x in perms])
        print(f"{label}: pooled {pooled:+.4f}, shuffle-null mean {null_p.mean():+.4f}, one-sided p "
              f"{(null_p >= pooled).mean():.4f}; stratified (weighted by after count) {st:+.4f}, null mean "
              f"{null_s.mean():+.4f}, one-sided p {(null_s >= st).mean():.4f}")  # fmt: skip


def veils() -> None:
    """Print the pooled contrast without the eruptions whose before windows may hold an earlier veil."""
    data = load()
    for drop in (("Tambora 1815", "Cosigüina 1835"),):
        ev = {k: v for k, v in EVENTS.items() if k not in drop}
        print(f"without {', '.join(drop)}:", _pooled(data=data, events=ev))
        only = {k: (v[2], v[1], v[2]) for k, v in EVENTS.items() if k in drop}
        d = np.concatenate([contrasts(data=data, before=b, after=a, placebo=p, shift=0) for b, a, p in only.values()])
        print(f"{', '.join(drop)} against their placebo window only: {len(d)} pairs, contrast {d.mean():+.4f}, "
              f"one-sided p {flip_p(d=d, sign=1):.4f}")  # fmt: skip


if __name__ == "__main__":
    {"windows": windows, "drift": drift, "power": power, "zerefos": zerefos, "selection": selection,
     "classifier": classifier, "intervals": intervals, "strata": strata, "veils": veils}[sys.argv[1]]()  # fmt: skip
