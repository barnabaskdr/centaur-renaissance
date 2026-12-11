"""Roadmap #039: how small a planted line-start key restart #038's test detects, which line-breaking rule best
reproduces the page breaks on held-out paragraphs, and whether the surviving doublets are spaced by a counter.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.line_start_restart_reach
"""

import sys
from functools import partial

import numpy as np
from scipy.stats import binomtest

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.line_start_excess import distinct_position_openers as aq
from liber_primus.statistics.line_start_excess import line_start_synthetic_pages as am
from liber_primus.statistics.line_start_excess import plaintext_line_start_signal as an

SHARES = (0.05, 0.1, 0.2, 0.3, 0.5)
SETS = 100
DETECT = 0.8
EXPONENTS = (1, 1.5, 2, 3, 4, 6)
STRETCHES = (50, 100, 200, 400, 800)
EXTRA = (0, 20, 40, 80)
IDENTIFIED = 0.95
EVERY = 5
SIMS = 2_000


def power(texts: list[list[list[int]]], counts: list[int], gw: np.ndarray, limit: float, space: float, rng) -> None:
    """Print the detection rate of a planted line-start restart per share."""
    print("AR1 detection of a line-key restart on a share q of opening words (AQ's test, 99th percentile):")
    best = None
    for q in SHARES:
        hits = []
        for _ in range(SETS):
            text = texts[int(rng.integers(len(texts)))]
            start = int(rng.integers(len(text) - sum(counts) + 1))
            plain = text[start : start + sum(counts)]
            want, rest = am.synthetic(
                plain=plain, counts=counts, family="stream", periods=(), gw=gw, limit=limit, space=space, rng=rng
            )
            k0, initials = int(rng.integers(lp.N)), [w[0] for w in plain]
            want = [
                [(initials[int(rng.integers(len(initials)))] + k0) % lp.N, *w[1:]] if rng.random() < q else w
                for w in want
            ]
            obs = an.score(want=want, rest=rest, idx=np.zeros((1, len(want)), int), level=99)[0]
            null = aq.distinct_ioc(
                firsts=np.array([w[0] for w in rest]), idx=an.fine(want=want, rest=rest, gw=gw, rng=rng)
            )
            hits.append(obs > np.percentile(null, 99))
        rate = float(np.mean(hits))
        if best is None and rate >= DETECT:
            best = q
        print(f"   q {q}: detected in {rate:.2f}")
    print(f"   smallest q detected in {DETECT} or more: {best}")


def rules(gw: np.ndarray, space: float) -> None:
    """Compare line-breaking rules on held-out paragraphs."""
    paras, scored, _ = ag3.runs(join=False)
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    halves = [
        ([p for i, p in enumerate(paras) if i % 2 == h], [s for i, s in enumerate(scored) if i % 2 == h])
        for h in (0, 1)
    ]
    families = {
        "greedy": [(e, None) for e in EXTRA],
        **{f"slack^{x}": [(e, partial(lambda s, x: s**x, x=x)) for e in EXTRA] for x in EXPONENTS},
        **{f"TeX stretch {s}": [(e, partial(ag3.tex, stretch=s)) for e in EXTRA] for s in STRETCHES},
    }
    print(f"AR2 held-out breaks reproduced (widest line {limit:.0f} px), fitted on alternate paragraphs:")
    top = (0.0, "")
    for name, settings in families.items():
        fits = []
        for extra, cost in settings:
            fit = []
            for ps, ss in halves:
                if cost is None:
                    hit = sum(
                        len(
                            s
                            & af3.greedy(
                                w=np.array([gw[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln]),
                                space=space,
                                limit=limit + extra,
                            )
                        )
                        for p, s in zip(ps, ss, strict=True)
                    )
                    fit.append(hit / sum(map(len, ss)))
                else:
                    fit.append(ag3.score(paras=ps, scored=ss, gw=gw, space=space, limit=limit + extra, cost=cost))
            fits.append((fit[0], fit[1], extra))
        a, b, extra = max(fits)
        top = max(top, (b, name))
        print(f"   {name}: best fit +{extra} px ({a:.3f}); held out {b:.3f}")
    print(f"   best held out {top[0]:.3f} ({top[1]}); identified {top[0] >= IDENTIFIED}")


def survivors(rng) -> None:
    """Test whether surviving doublets are spaced by a counter."""
    segs = lp.segments()
    streams = [s for s in ([r for w in segs[i][0] for r in w] for i in lp.UNSOLVED) if len(s) > 50]
    pos, offset = [], 0
    for s in streams:
        pos += [offset + j for j in range(len(s) - 1) if s[j] == s[j + 1]]
        offset += len(s) - 1
    n, k = offset, len(pos)
    gaps = np.diff(pos)
    obs = gaps.std() / gaps.mean()
    expected = n / lp.N
    p = k / expected
    ci = binomtest(k=k, n=round(expected), p=p).proportion_ci(confidence_level=0.95)
    print(f"AR3 survivors {k} of an expected {expected:.0f}; rate {p:.3f} (95% {ci.low:.3f}-{ci.high:.3f})")
    print(
        "   "
        + ", ".join(
            f"{name} {v:.3f} inside {ci.low <= v <= ci.high}"
            for name, v in (("1/5", 1 / 5), ("5/29", 5 / 29), ("6/29", 6 / 29))
        )
    )
    sims: dict[str, list[float]] = {"random": [], f"every {EVERY}th": []}
    for _ in range(SIMS):
        would = np.flatnonzero(rng.random(n) < 1 / lp.N)
        for name, keep in (
            ("random", would[rng.random(len(would)) < p]),
            (f"every {EVERY}th", would[int(rng.integers(EVERY)) :: EVERY]),
        ):
            g = np.diff(keep)
            sims[name].append(g.std() / g.mean())
    print(f"   gap coefficient of variation {obs:.3f}")
    for name, v in sims.items():
        lo, hi = np.percentile(v, (2.5, 97.5))
        print(f"   {name}: 95% range {lo:.3f}-{hi:.3f}; excluded {not lo <= obs <= hi}")


def main() -> None:
    """Run the restart power, rule comparison and doublet spacing."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras = af3.paragraphs(pages=af1.pages())
    counts = [sum(len(x) for x in p) for p in paras]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    texts = [t for name, t in k1.texts().items() if len(t) >= sum(counts) and name != "solved Liber Primus"]
    print(f"python {sys.version.split()[0]}; outside texts {len(texts)}; sets {SETS} per share; simulations {SIMS}")
    power(texts=texts, counts=counts, gw=gw, limit=limit, space=space, rng=rng)
    rules(gw=gw, space=space)
    survivors(rng=rng)


if __name__ == "__main__":
    main()
