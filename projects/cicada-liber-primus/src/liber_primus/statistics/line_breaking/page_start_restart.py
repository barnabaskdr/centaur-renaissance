"""Roadmap #040: a key restart confined to page and paragraph starts, whether surviving doublets avoid short gaps, and
which breaks the best line-breaking rule misses.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.page_start_restart
"""

import re
import sys
from functools import partial

import numpy as np
from scipy.stats import fisher_exact

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.line_start_excess import distinct_position_openers as aq
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.line_start_excess import line_start_synthetic_pages as am
from liber_primus.statistics.line_start_excess import plaintext_line_start_signal as an

STARTS = ("page", "after end")
SHARES = (0.5, 1.0)
SETS = 100
POWER = 0.8
GAPS = (10, 30, 100)
SIMS = 2_000
STRETCH = 50
ALPHA = 0.01 / 3


def test(sub: list[list[int]], rest: list[list[int]], gw: np.ndarray, rng) -> tuple[float, float]:
    """Return the words' first-rune IoC and the 99th percentile of its distinct-position fine-match null."""
    obs = af2.ioc(np.array([[w[0] for w in sub]]))[0]
    null = aq.distinct_ioc(firsts=np.array([w[0] for w in rest]), idx=an.fine(want=sub, rest=rest, gw=gw, rng=rng))
    return float(obs), float(np.percentile(null, 99))


def starts(gw: np.ndarray, space: float, rng) -> None:
    """Test a key restart confined to page and paragraph starts."""
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    texts = [t for name, t in k1.texts().items() if len(t) >= sum(counts) and name != "solved Liber Primus"]
    opening, rest = ai1.words()
    sub = [w for w, g, _ in opening if g in STARTS]
    print(f"AS1 structural openers {len(sub)}; power from {SETS} synthetic sets per share:")
    power = {}
    for q in SHARES:
        hits = []
        for _ in range(SETS):
            text = texts[int(rng.integers(len(texts)))]
            start = int(rng.integers(len(text) - sum(counts) + 1))
            plain = text[start : start + sum(counts)]
            want, other = am.synthetic(
                plain=plain, counts=counts, family="stream", periods=(), gw=gw, limit=limit, space=space, rng=rng
            )
            k0, initials = int(rng.integers(lp.N)), [w[0] for w in plain]
            pick = [want[i] for i in rng.choice(len(want), size=len(sub), replace=False)]
            pick = [
                [(initials[int(rng.integers(len(initials)))] + k0) % lp.N, *w[1:]] if rng.random() < q else w
                for w in pick
            ]
            obs, line = test(sub=pick, rest=other, gw=gw, rng=rng)
            hits.append(obs > line)
        power[q] = float(np.mean(hits))
        print(f"   q {q}: detected in {power[q]:.2f}")
    obs, line = test(sub=sub, rest=rest, gw=gw, rng=rng)
    informative = power[max(SHARES)] >= POWER
    print(f"   real: IoC {obs:.3f} against 99th {line:.3f}; above {obs > line}; informative {informative}")
    print(f"   restart at every structural start excluded {informative and obs <= line}")


def spacing(rng) -> None:
    """Test whether surviving doublets avoid short gaps."""
    segs = lp.segments()
    streams = [s for s in ([r for w in segs[i][0] for r in w] for i in lp.UNSOLVED) if len(s) > 50]
    pos, offset = [], 0
    for s in streams:
        pos += [offset + j for j in range(len(s) - 1) if s[j] == s[j + 1]]
        offset += len(s) - 1
    gaps = np.diff(pos)
    p = len(pos) / (offset / lp.N)
    sims = []
    for _ in range(SIMS):
        would = np.flatnonzero(rng.random(offset) < 1 / lp.N)
        g = np.diff(would[rng.random(len(would)) < p])
        sims.append([*(np.mean(g < d) for d in GAPS), g.min()])
    sims = np.array(sims)
    print(f"AS2 survivor gaps {len(gaps)}; against {SIMS} random-survival series:")
    for j, label in enumerate([*(f"share under {d}" for d in GAPS), "shortest gap"]):
        o = gaps.min() if j == len(GAPS) else np.mean(gaps < GAPS[j])
        lo, hi = np.percentile(sims[:, j], (2.5, 97.5))
        print(f"   {label}: {o:.3f}; random 95% {lo:.3f}-{hi:.3f}")
    low = np.mean(gaps < GAPS[1]) < np.percentile(sims[:, 1], 2.5)
    print(f"   refractory rule supported {low}")


def cut_paragraphs() -> list[bool]:
    """Return, for each of #028.3's page-cut paragraphs in order, whether a page end cut it."""
    out, para = [], False
    for ls in af1.pages():
        if para:
            out.append(True)
            para = False
        for x in ls:
            ws = [w for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            para = para or bool(ws)
            if x[-1] in aa4.ENDS:
                out.append(False)
                para = False
    if para:
        out.append(True)
    return out


def misses(gw: np.ndarray, space: float) -> None:
    """List which breaks the best line-breaking rule misses."""
    paras, scored, _ = ag3.runs(join=False)
    cut = cut_paragraphs()
    if len(cut) != len(paras):
        raise ValueError(f"{len(cut)} cut flags for {len(paras)} paragraphs")
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    rows = []
    for p, keep, c in zip(paras, scored, cut, strict=True):
        w = np.array([gw[[lp.IDX[ch] for ch in wd]].sum() for ln in p for wd in ln])
        got = ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH))
        starts = np.cumsum([len(ln) for ln in p])[:-1]
        for b in keep:
            line = int(np.flatnonzero(starts == b)[0]) + 1
            rows.append((b in got, c, w[b], line >= len(p) - 2))
    hit = np.array([r[0] for r in rows])
    wide = np.array([r[2] for r in rows]) > np.median([r[2] for r in rows])
    print(f"AS3 breaks {len(rows)}; TeX stretch {STRETCH} misses {np.mean(~hit):.3f}; Fisher threshold {ALPHA:.4f}")
    for label, f in (
        ("paragraph cut by a page end", np.array([r[1] for r in rows])),
        ("next word wider than the median", wide),
        ("break in the last two lines", np.array([r[3] for r in rows])),
    ):
        table = [[int(np.sum(~hit & f)), int(np.sum(hit & f))], [int(np.sum(~hit & ~f)), int(np.sum(hit & ~f))]]
        p = float(fisher_exact(table).pvalue)
        print(
            f"   {label}: misses {np.mean(~hit[f]):.3f} of {f.sum()} against {np.mean(~hit[~f]):.3f} of {(~f).sum()}; "
            f"p {p:.4f}; cause {p < ALPHA}"
        )


def main() -> None:
    """Run the page-start restart, spacing and misses analyses."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    print(f"python {sys.version.split()[0]}; nulls {ai1.NULLS}; sets {SETS}; simulations {SIMS}")
    starts(gw=gw, space=space, rng=rng)
    spacing(rng=rng)
    misses(gw=gw, space=space)


if __name__ == "__main__":
    main()
