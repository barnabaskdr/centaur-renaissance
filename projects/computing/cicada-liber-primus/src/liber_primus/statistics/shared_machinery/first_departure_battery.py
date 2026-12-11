"""Roadmap #007, battery 1: does the unsolved ciphertext depart from randomness besides its doublet deficit? Each
statistic is set against a doublet-matched null keeping segment, word, line and page layout and the doublet count,
with runes drawn at the observed frequencies (#007.1: uniform). Three calibration controls.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.shared_machinery.first_departure_battery
"""

import lzma
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp

N = lp.N
NULL = 2000
CONTROL_NULL = 400
FAMILY_Q = 0.99
P = np.array(lp.primes(N))
BREAKS = set("-.&§")


@dataclass(frozen=True, slots=True)
class Layout:
    seg: np.ndarray
    page: np.ndarray
    word_start: np.ndarray
    word_end: np.ndarray
    line_start: np.ndarray
    page_start: np.ndarray


def unsolved() -> tuple[np.ndarray, Layout]:
    """iddqd master: '$' ends a segment, '%' a page, '/' a line, '-', '.', '&' and '§' separate words."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    runes, seg, page, ws, ls, ps = [], [], [], [], [], []
    pg = 0
    for si, s in enumerate(body.split("$")[:-1]):
        if si not in lp.UNSOLVED:
            pg += s.count("%")
            continue
        word, line, newpage = True, True, True
        for ch in s:
            if ch in lp.IDX:
                runes.append(lp.IDX[ch])
                seg.append(si)
                page.append(pg)
                ws.append(word)
                ls.append(line)
                ps.append(newpage)
                word = line = newpage = False
            elif ch in BREAKS:
                word = True
            elif ch == "/":
                line = True
            elif ch == "%":
                word = line = newpage = True
                pg += 1
    return np.array(runes), layout(seg=seg, page=page, ws=ws, ls=ls, ps=ps)


def layout(seg: list[int], page: list[int], ws: list[bool], ls: list[bool], ps: list[bool]) -> Layout:
    """Return the layout of segment, page, word, line and page starts."""
    seg_a, ws_a = np.array(seg), np.array(ws)
    we = np.r_[ws_a[1:] | (seg_a[1:] != seg_a[:-1]), True]
    return Layout(seg_a, np.array(page), ws_a, we, np.array(ls), np.array(ps))


def english_controls(lay: Layout) -> dict[str, np.ndarray]:
    """Return the #003.1–#003.3 calibration texts: English in the unsolved segment sizes, with its own word breaks."""
    words, flat, ws = english(), [], []
    total = len(lay.seg)
    for w in words:
        if len(flat) >= total:
            break
        flat += w
        ws += [True] + [False] * (len(w) - 1)
    plain = np.array(flat[:total])
    rng = np.random.default_rng(1033)
    sub = rng.permutation(N)
    out = {"C1 uniform key, skip": [], "C2 totient-prime key, skip": [], "C3 substitution": sub[plain]}
    for s in np.unique(lay.seg):
        p = plain[lay.seg == s].tolist()
        out["C1 uniform key, skip"] += avoid.encipher(
            p, key=avoid.keys("uniform random", 3 * len(p)), rule="skip key", rate=0.81
        )
        out["C2 totient-prime key, skip"] += avoid.encipher(
            p, key=avoid.keys("totient primes", 3 * len(p)), rule="skip key", rate=0.81
        )
    return {k: np.array(v) for k, v in out.items()} | {"_ws": np.array(ws[:total])}


def control_layout(lay: Layout, *, ws: np.ndarray) -> Layout:
    """Return a layout with pages of 600 runes per segment for the controls."""
    pos = np.concatenate([np.arange((lay.seg == s).sum()) for s in np.unique(lay.seg)])
    return layout(
        seg=lay.seg.tolist(),
        page=(lay.seg * 100 + pos // 600).tolist(),
        ws=ws.tolist(),
        ls=(pos % 40 == 0).tolist(),
        ps=(pos % 600 == 0).tolist(),
    )


def null_text(rng: np.random.Generator, *, lay: Layout, freq: np.ndarray, rate: float) -> np.ndarray:
    """Return a random text at the given frequencies with doublets redrawn at the rate."""
    c = rng.choice(N, size=len(lay.seg), p=freq)
    coin = np.r_[False, (lay.seg[1:] == lay.seg[:-1]) & (rng.random(len(c) - 1) < rate)]
    while True:
        idx = np.flatnonzero(coin[1:] & (c[1:] == c[:-1])) + 1
        if not len(idx):
            return c
        new = rng.choice(N, size=len(idx), p=freq)
        bad = new == c[idx - 1]
        while bad.any():
            new[bad] = rng.choice(N, size=int(bad.sum()), p=freq)
            bad = new == c[idx - 1]
        c[idx] = new


def chi2_flat(counts: np.ndarray) -> float:
    """Return the chi-square of counts against a flat expectation."""
    e = counts.sum() / len(counts)
    return float(((counts - e) ** 2 / e).sum())


def chi2_table(t: np.ndarray) -> float:
    """Return the chi-square of a contingency table."""
    t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
    e = np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum()
    return float(((t - e) ** 2 / e).sum())


def entropy(counts: np.ndarray) -> float:
    """Return the Shannon entropy of counts in bits."""
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def bm_gf29(s: np.ndarray) -> int:
    """Berlekamp-Massey linear complexity of s over GF(29)."""
    n = len(s)
    c, b = np.zeros(n + 1, dtype=np.int64), np.zeros(n + 1, dtype=np.int64)
    c[0] = b[0] = 1
    big_l, m, bb = 0, 1, 1
    for i in range(n):
        d = int((s[i] + c[1 : big_l + 1] @ s[i - big_l : i][::-1]) % N) if big_l else int(s[i] % N)
        if d == 0:
            m += 1
            continue
        coef = d * pow(bb, N - 2, N) % N
        t = c.copy()
        c[m:] = (c[m:] - coef * b[: n + 1 - m]) % N
        if 2 * big_l <= i:
            big_l, b, bb, m = i + 1 - big_l, t, d, 1
        else:
            m += 1
    return big_l


def stats(c: np.ndarray, lay: Layout) -> dict[str, float]:
    """Return the battery 1 statistics of a ciphertext."""
    same1 = lay.seg[1:] == lay.seg[:-1]
    same2 = lay.seg[2:] == lay.seg[:-2]
    a, b = c[:-1][same1], c[1:][same1]
    d = (b - a) % N
    out = {"S1 unigram chi-square vs uniform": chi2_flat(np.bincount(c, minlength=N).astype(float))}
    t = np.zeros((N, N))
    np.add.at(t, (a, b), 1)
    t[np.arange(N), np.arange(N)] = np.nan
    off = ~np.isnan(t)
    e = np.outer(np.nansum(t, axis=1), np.nansum(t, axis=0))
    e = e / e[off].sum() * np.nansum(t)
    off &= e > 0  # a rune absent from the text has no expected pairs
    out["S2 adjacent-pair independence off the diagonal"] = float(((t[off] - e[off]) ** 2 / e[off]).sum())
    out["S3 adjacent sums mod 29"] = chi2_flat(np.bincount((a + b) % N, minlength=N).astype(float))
    out["S4a adjacent differences 1-28"] = chi2_flat(np.bincount(d, minlength=N)[1:].astype(float))
    out["S4b near-doublets (difference ±1)"] = float(((d == 1) | (d == N - 1)).sum())
    a2, m2, b2 = c[:-2][same2], c[1:-1][same2], c[2:][same2]
    out["S5a ABA triples"] = float(((a2 == b2) & (m2 != a2)).sum())
    out["S5b lag-2 differences"] = chi2_flat(np.bincount((b2 - a2) % N, minlength=N).astype(float))
    pa, pb = P[a], P[b]
    out["S6a prime-value sums mod 29"] = chi2_flat(np.bincount((pa + pb) % N, minlength=N).astype(float))
    out["S6b prime-value differences mod 29"] = chi2_flat(np.bincount((pb - pa) % N, minlength=N).astype(float))
    tri = (a2 * N + m2) * N + b2
    out["S7 conditional entropy H(c3 | c1 c2)"] = entropy(np.bincount(tri, minlength=N**3)) - entropy(
        np.bincount(a2 * N + m2, minlength=N**2)
    )
    mi = 0.0
    for lag in range(2, 11):
        s = lay.seg[lag:] == lay.seg[:-lag]
        x, y = c[:-lag][s], c[lag:][s]
        mi += entropy(np.bincount(x, minlength=N)) + entropy(np.bincount(y, minlength=N))
        mi -= entropy(np.bincount(x * N + y, minlength=N**2))
    out["S8 mutual information, lags 2-10"] = mi
    out["S9 lzma size"] = float(len(lzma.compress(c.astype(np.uint8).tobytes(), preset=9)))
    lc = 0.0
    for s in np.unique(lay.seg):
        x = c[lay.seg == s]
        if len(x) >= 500:
            lc += bm_gf29(s=x) - len(x) / 2
    out["S10 linear complexity over GF(29) minus n/2"] = lc
    sg = np.sign(np.where(same1, c[1:] - c[:-1], 0))
    runs = 0.0
    for s in np.unique(lay.seg):
        x = sg[(lay.seg[1:] == s) & same1]
        x = x[x != 0]
        runs += 1 + (x[1:] != x[:-1]).sum()
    out["S11 runs up and down"] = runs
    gaps = []
    for s in np.unique(lay.seg):
        x = c[lay.seg == s]
        for r in range(N):
            gaps.append(np.diff(np.flatnonzero(x == r)))
    g = np.concatenate(gaps)
    edges = np.array([1, 2, 3, 6, 11, 21, 41, 81, 10**6])
    ref = np.diff(1 - (1 - 1 / N) ** (edges - 1)) * len(g)
    out["S12 gap lengths between equal runes"] = float(((np.histogram(g, bins=edges)[0] - ref) ** 2 / ref).sum())
    cat = np.where(lay.word_start & lay.word_end, 0, np.where(lay.word_start, 1, np.where(lay.word_end, 2, 3)))
    wt = np.zeros((4, N))
    np.add.at(wt, (cat, c), 1)
    out["S13 rune by position in word"] = chi2_table(wt)
    for name, mask in (("S14a rune at line starts", lay.line_start), ("S14b rune at page starts", lay.page_start)):
        mt = np.zeros((2, N))
        np.add.at(mt, (mask.astype(int), c), 1)
        out[name] = chi2_table(mt)
    pt = np.zeros((lay.page.max() + 1, N))
    np.add.at(pt, (lay.page, c), 1)
    out["S15 rune by page"] = chi2_table(pt)
    for k in (3, 4):
        s = np.ones(len(c) - k + 1, dtype=bool)
        for j in range(1, k):
            s &= lay.seg[j : len(c) - k + 1 + j] == lay.seg[: len(c) - k + 1]
        code = sum(c[j : len(c) - k + 1 + j] * N ** (k - 1 - j) for j in range(k))[s]
        _, cnt = np.unique(code, return_counts=True)
        out[f"S16{'ab'[k - 3]} repeated {k}-grams"] = float((cnt >= 2).sum())
    r = []
    for vals in (c.astype(float), P[c].astype(float)):
        for lag in range(1, 6):
            s = lay.seg[lag:] == lay.seg[:-lag]
            r.append(abs(np.corrcoef(vals[:-lag][s], vals[lag:][s])[0, 1]))
    out["S17 max |autocorrelation| of values, lags 1-5"] = float(max(r))
    pos = np.concatenate([np.arange((lay.seg == s).sum()) for s in np.unique(lay.seg)])
    best = -np.inf
    for k in range(2, 31):
        kt = np.zeros((k, N))
        np.add.at(kt, (pos % k, c), 1)
        df = (k - 1) * (N - 1)
        best = max(best, (chi2_table(kt) - df) / np.sqrt(2 * df))
    out["S18 max over periods 2-30 of rune by position mod k"] = float(best)
    return out


def markov_text(rng: np.random.Generator, *, lay: Layout, freq: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """First-order Markov surrogate: each segment starts at the rune frequencies, then follows the transitions."""
    cum = np.cumsum(trans, axis=1)
    u = rng.random(len(lay.seg))
    c = np.empty(len(lay.seg), dtype=np.int64)
    start = np.r_[True, lay.seg[1:] != lay.seg[:-1]]
    first = np.searchsorted(np.cumsum(freq), u[start])
    k = 0
    for i in range(len(c)):
        if start[i]:
            c[i] = min(first[k], N - 1)
            k += 1
        else:
            c[i] = min(int(np.searchsorted(cum[c[i - 1]], u[i])), N - 1)
    return c


def euler_shuffle(rng: np.random.Generator, *, s: np.ndarray) -> np.ndarray:
    """Altschul-Erickson shuffle: a uniform random sequence with exactly s's bigram counts, first and last runes."""
    out_edges: dict[int, list[int]] = {}
    for a, b in zip(s[:-1].tolist(), s[1:].tolist(), strict=True):
        out_edges.setdefault(a, []).append(b)
    last, exit_edge, in_tree = int(s[-1]), {}, {int(s[-1])}
    for start in out_edges:
        u, path = start, {}
        while u not in in_tree:
            path[u] = out_edges[u][rng.integers(len(out_edges[u]))]
            u = path[u]
        u = start
        while u not in in_tree:  # loop erasure: keep only the last exit taken from each vertex on the walk
            exit_edge[u] = path[u]
            in_tree.add(u)
            u = path[u]
    order = {}
    for v, outs in out_edges.items():
        rest = list(outs)
        if v != last:
            rest.remove(exit_edge[v])
        rng.shuffle(rest)
        order[v] = rest + ([exit_edge[v]] if v != last else [])
    pos = dict.fromkeys(order, 0)
    walk = [int(s[0])]
    for _ in range(len(s) - 1):
        v = walk[-1]
        walk.append(order[v][pos[v]])
        pos[v] += 1
    return np.array(walk)


def job(args: tuple) -> list[dict[str, float]]:
    """Return the null statistics of one worker chunk."""
    seed, lay, freq, rate, n, fn, trans, obs = args
    rng = np.random.default_rng(seed)
    uni = np.full(N, 1 / N)
    out = []
    for _ in range(n):
        if obs is not None:
            x = np.concatenate([euler_shuffle(rng=rng, s=obs[lay.seg == g]) for g in np.unique(lay.seg)])
        elif trans is None:
            x = null_text(rng=rng, lay=lay, freq=freq, rate=rate)
        else:
            x = markov_text(rng, lay=lay, freq=freq, trans=trans)
        s = fn(c=x, lay=lay)
        if "S1 unigram chi-square vs uniform" in s:
            s["S1 unigram chi-square vs uniform"] = stats_s1(rng=rng, lay=lay, uni=uni, rate=rate)
        out.append(s)
    return out


def stats_s1(rng: np.random.Generator, *, lay: Layout, uni: np.ndarray, rate: float) -> float:
    """Return the S1 chi-square of one uniform null text."""
    return chi2_flat(np.bincount(null_text(rng=rng, lay=lay, freq=uni, rate=rate), minlength=N).astype(float))


def battery(
    name: str,
    *,
    c: np.ndarray,
    lay: Layout,
    n_null: int,
    seed: int,
    fn=stats,
    markov: bool = False,
    q: float = FAMILY_Q,
    euler: bool = False,
) -> tuple[dict[str, float], float, bool]:
    """Print the z of each statistic of a text against its doublet-matched null."""
    same1 = lay.seg[1:] == lay.seg[:-1]
    dbl = int((c[1:][same1] == c[:-1][same1]).sum())
    freq = np.bincount(c, minlength=N) / len(c)
    rate = max(0.0, 1 - dbl / (same1.sum() * (freq**2).sum()))
    rng = np.random.default_rng(seed + 10**6)
    got = np.mean(
        [
            (lambda x: (x[1:][same1] == x[:-1][same1]).sum())(null_text(rng, lay=lay, freq=freq, rate=rate))
            for _ in range(200)
        ]
    )
    rate = min(1.0, max(0.0, 1 - (1 - rate) * dbl / got))  # redraws can seed new doublets, so match the mean once
    trans = None
    if markov:
        t = np.ones((N, N)) * 1e-9
        np.add.at(t, (c[:-1][same1], c[1:][same1]), 1)
        trans = t / t.sum(axis=1, keepdims=True)
    chunks = 24
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [
            r
            for rs in pool.map(
                job,
                [(seed + i, lay, freq, rate, n_null // chunks, fn, trans, c if euler else None) for i in range(chunks)],
            )
            for r in rs
        ]
    obs = fn(c=c, lay=lay)
    keys = list(obs)
    arr = np.array([[r[k] for k in keys] for r in rows])
    half = len(arr) // 2
    mu, sd = arr[:half].mean(axis=0), arr[:half].std(axis=0, ddof=1)
    fam = np.quantile(np.abs((arr[half:] - mu) / sd).max(axis=1), q)
    z = {k: float((obs[k] - mu[i]) / sd[i]) for i, k in enumerate(keys)}
    flagged = any(abs(v) > fam for v in z.values())
    kind = "bigram-exact shuffles" if euler else "Markov surrogates" if markov else f"redraw rate {rate:.3f}"
    print(f"\n== {name}: runes {len(c)}, doublets {dbl}, {kind}, null texts {len(arr)}")
    print(f"   family-wise line |z| > {fam:.2f} ({q:.1%} of the null's max |z| over {len(keys)} statistics)")
    for k in keys:
        mark = "  DEPARTURE" if abs(z[k]) > fam else ""
        print(f"   {z[k]:+7.2f}  {k}: {obs[k]:.4g}{mark}")
    return z, float(fam), flagged


def halves(
    c: np.ndarray, lay: Layout, z: dict[str, float], fam: float, fn=stats, markov: bool = False, euler: bool = False
) -> None:
    """Print the flagged statistics again on each half of the text."""
    hit = [k for k, v in z.items() if abs(v) > fam]
    if not hit:
        return
    pos = np.concatenate([np.arange((lay.seg == s).sum()) / (lay.seg == s).sum() for s in np.unique(lay.seg)])
    for half_name, mask in (("first half of each segment", pos < 0.5), ("second half", pos >= 0.5)):
        sub = Layout(*(getattr(lay, f)[mask] for f in Layout.__slots__))
        hz, _, _ = battery(
            name=f"replication, {half_name}",
            c=c[mask],
            lay=sub,
            n_null=NULL // 2,
            seed=7000,
            fn=fn,
            markov=markov,
            euler=euler,
        )
        for k in hit:
            print(f"   replication {half_name}: {k} z {hz[k]:+.2f} (needs |z| > 2, sign {np.sign(z[k]):+.0f})")


def main() -> None:
    """Run the battery on the unsolved text and the calibration controls."""
    c, lay = unsolved()
    print(
        f"python {sys.version.split()[0]}; unsolved runes {len(c)}, segments {len(np.unique(lay.seg))}, "
        f"pages {len(np.unique(lay.page))}, words {int(lay.word_start.sum())}"
    )
    ctl = english_controls(lay=lay)
    clay = control_layout(lay=lay, ws=ctl.pop("_ws"))
    verdict = {}
    for i, (name, text) in enumerate(ctl.items()):
        verdict[name] = battery(name=f"control {name}", c=text, lay=clay, n_null=CONTROL_NULL, seed=100 * i)[2]
    ok = verdict["C3 substitution"] and not verdict["C1 uniform key, skip"]
    print(
        f"\ncalibration: C3 flagged {verdict['C3 substitution']}, C1 flagged {verdict['C1 uniform key, skip']} → "
        f"{'battery interpretable' if ok else 'BATTERY NOT INTERPRETABLE'}; C2 flagged "
        f"{verdict['C2 totient-prime key, skip']} (power against a structured key under the skip rule)"
    )
    z, fam, _ = battery(name="unsolved pages", c=c, lay=lay, n_null=NULL, seed=3301)
    halves(c=c, lay=lay, z=z, fam=fam)


if __name__ == "__main__":
    main()
