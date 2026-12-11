"""Roadmap #104: #099's text streams with page 56's F interrupters, on each unsolved segment whole, judged against a
pooled-spread line: #102's law fitted to 3 permuted copies per segment plus a Gumbel tail on the pooled deviations.
Every stream's maximum per segment and copy goes to a table beside the output.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.per_word_shift.text_streams_whole_segments
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.scoring_floors import line_law_fit as r102
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES, ALPHA = 3, 0.01
TABLE = lp.RESULTS / "keysearch" / "r104_stream_maxima_2026-10-31.tsv"


def programme_at(
    c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, offs: np.ndarray, excl: int
) -> np.ndarray:
    """Return #099's programme score at arbitrary offsets, each word scored only at the shifts its earlier Fs allow."""
    nf = int((c == lp.F).sum())
    dp = np.full((len(offs), nf + 1), -np.inf)
    dp[:, 0] = 0.0
    ndiff = 0
    for j in np.unique(widx):
        pos = np.flatnonzero(widx == j)
        ndiff += len(pos) - 1
        fs = [int(t) for t in pos if c[t] == lp.F]
        reach = int((c[: pos[0]] == lp.F).sum())
        new = np.full_like(dp, -np.inf)
        ext = np.unique(offs[:, None] - np.arange(reach + 1)[None, :])
        ext = ext[ext >= 0]
        for r in range(len(fs) + 1):
            for inter in combinations(fs, r):
                ll0 = r99.word_ll(c=c, pos=pos, inter=inter, k=k, form=form, offs=ext, excl=excl)
                for s in range(reach + 1):
                    at = offs - s
                    shifted = np.where(at >= 0, ll0[np.searchsorted(ext, np.maximum(at, ext[0]))], -np.inf)
                    new[:, s + r] = np.maximum(new[:, s + r], dp[:, s] + shifted)
        dp = new
    return dp.max(axis=1) / ndiff


def search(c: np.ndarray, widx: np.ndarray, k: np.ndarray, excl: int) -> tuple[float, str]:
    """Return the best whole-segment score over the 60-rune programme's top offsets and every form."""
    n = len(k) - len(c)
    best = (-99.0, "")
    for form in r91.FORMS:
        pre = np.empty(n)
        for a in range(0, n, r99.CHUNK):
            offs = np.arange(a, min(a + r99.CHUNK, n))
            pre[a : a + len(offs)] = r99.programme(
                c=c[: r99.PRE], widx=widx[: r99.PRE], k=k, form=form, offs=offs, excl=excl
            )
        top = np.sort(np.argsort(-pre)[: r99.TOP])
        sc = programme_at(c=c, widx=widx, k=k, form=form, offs=top, excl=excl)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), f"{form} offset {int(top[j])}")
    return best


def pooled_lines(maxima: dict[int, np.ndarray], *, diffs: dict[int, int], q: float) -> dict[int, float]:
    """Return each segment's law value plus the pooled Gumbel quantile, or its highest copy maximum if higher."""
    x = np.concatenate([np.full(len(m), 1 / np.sqrt(diffs[i])) for i, m in maxima.items()])
    y = np.concatenate(list(maxima.values()))
    b, a = np.polyfit(x, y, deg=1)
    dev = y - (a + b * x)
    beta = float(np.std(dev)) * np.sqrt(6) / np.pi
    tail = float(np.mean(dev)) - 0.5772 * beta - beta * np.log(-np.log(q))
    return {i: max(a + b / np.sqrt(diffs[i]) + tail, float(m.max())) for i, m in maxima.items()}


def _work(item: tuple[str, list[tuple]]) -> list[tuple]:
    name, texts = item
    k = r96.streams()[name]
    rows = []
    for i, copy, c, widx in texts:
        if len(k) > len(c) + r99.TOP:
            sc, desc = search(c=c, widx=widx, k=k, excl=-1)
            rows.append((name, i, copy, sc, desc))
    return rows


def _control(item: tuple[int, int, str, int, str, int, str]) -> tuple[float, str]:
    seed, seg, kname, off, form, woff, wname = item
    k, named = r96.streams()[kname], r95.streams()
    p, widx = r100.whole(words=lp.plain_segments()[seg])
    sign, kk = r91.FORMS[form]
    c, j = [], off
    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        c.append(int(sign * (r + kk * k[j] + named[wname][widx[t] + woff]) % lp.N))
        j += 1
    sc, desc = search(c=np.array(c), widx=widx, k=k, excl=seg)
    return sc, f"control {seed}: segment {seg} whole, {kname} {form} offset {off} → {desc}"


def main() -> None:
    """Plan controls, search every text stream on whole segments and copies, report the line."""
    rng = np.random.default_rng(3301)
    segs, ks = lp.segments(), r96.streams()
    texts, diffs = [], {}
    for i in lp.UNSOLVED:
        c, widx = r100.whole(words=segs[i][0])
        if len(c) >= r91.HEAD:
            diffs[i] = len(c) - len(segs[i][0])
            texts.append((i, -1, c, widx))
            texts += [(i, j, np.array(dshuffle(c=c, rng=rng), dtype=np.int64), widx) for j in range(COPIES)]
    names, wnames = list(ks), list(r95.streams())
    plan = []
    for s in range(r95.CONTROLS):
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        n = sum(map(len, lp.plain_segments()[seg]))
        fit = [name for name in names if len(ks[name]) > n + r99.TOP]
        kname = fit[rng.integers(len(fit))]
        plan.append(
            (
                s,
                seg,
                kname,
                int(rng.integers(len(ks[kname]) - n)),
                list(r91.FORMS)[rng.integers(3)],
                int(rng.integers(1_000)),
                wnames[rng.integers(len(wnames))],
            )
        )
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; segments {diffs}", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        ctrl = list(pool.map(_control, plan))
        rows = [r for rs in pool.map(_work, [(name, texts) for name in ks]) for r in rs]
    TABLE.write_text("".join(f"{n}\t{i}\t{j}\t{sc:.6f}\t{d}\n" for n, i, j, sc, d in rows))
    q = 1 - ALPHA / len(diffs)
    maxima = {i: np.array([max(r[3] for r in rows if r[1] == i and r[2] == j) for j in range(COPIES)]) for i in diffs}
    lines = pooled_lines(maxima=maxima, diffs=diffs, q=q)
    old = {int(m[1]): np.array([float(m[2]), float(m[3])]) for m in r102.ROW.finditer(r102.SOURCE.read_text())}
    named = pooled_lines(maxima=old, diffs=diffs, q=q)
    hits = 0
    for i in diffs:
        best = max((r for r in rows if r[1] == i and r[2] == -1), key=lambda r: r[3])
        hit = best[3] > lines[i]
        hits += hit
        print(
            f"   segment {i}: streams {sum(r[1] == i and r[2] == -1 for r in rows)}; copy maxima "
            f"{np.round(maxima[i], 3).tolist()}, line {lines[i]:.3f}; real max {best[3]:.3f} ({best[0]} {best[4]}); "
            f"hit {hit}; #101's ranges under this line {named[i]:.3f}"
        )
    top = max(lines.values())
    passed = sum(sc > top for sc, _ in ctrl)
    for sc, desc in ctrl:
        print(f"   {sc:.3f} {desc}; margin over the highest line {sc - top:.3f}")
    print(
        f"power gate: {passed} of {r95.CONTROLS} controls above the highest line {top:.3f}; test: {passed >= r95.GATE}"
    )
    print(f"#104 texts on whole segments: searches {len(rows)}; real hits {hits} of {len(diffs)} segments")
    for r in sorted((r for r in rows if r[2] == -1), key=lambda r: r[3], reverse=True)[:6]:
        print(f"   {r[3]:.3f} {r[0]} | segment {r[1]} {r[4]}")


if __name__ == "__main__":
    main()
