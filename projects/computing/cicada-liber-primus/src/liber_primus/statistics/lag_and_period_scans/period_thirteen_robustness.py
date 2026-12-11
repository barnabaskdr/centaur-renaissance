"""Roadmap #001.1: does the pages 54-55 period-13 excess survive a second transcription, a null permuting D = c_i -
c_(i-1) mod 29 itself, the page layout and each page alone? Score: mean column IoC x 29 over periods 13, 26, 39, 52,
as in period_claim_pages.py.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.period_thirteen_robustness
"""

import itertools

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.page_level import page_restart_depth as pagedepth
from liber_primus.statistics.lag_and_period_scans.period_claim_pages import col_ioc, diffs

K13 = (13, 26, 39, 52)
PERMS = 10000
LEE_REPS = 500
LEE_PERIODS = list(range(2, 21))  # period 1 is invariant under permuting D


def iddqd_lines():
    """Read pages 54-55 from the IDDQD transcription as lists of lines of rune indices."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    pages = body.split("$")[15].split("%")[-2:]
    return [[[lp.IDX[c] for c in ln if c in lp.IDX] for ln in pg.split("/")] for pg in pages]


def scream_pages():
    """Read pages 54-55 from the second transcription as lists of lines of rune indices."""
    text = lp.SCREAM.read_text(encoding="utf-8")
    out = []
    for head in ("## 71.jpg - 54.jpg", "## 72.jpg - 55.jpg"):
        block = text[text.index(head) :].split("\n## ", 1)[0]
        out.append(
            np.array([lp.IDX[c] for ln in block.splitlines() if ln.startswith("    ") for c in ln if c in lp.IDX])
        )
    return out


def score(d, periods=K13):
    """Return the mean column IoC of a difference stream over the periods 13, 26, 39 and 52."""
    return float(np.mean([col_ioc(d, period=p) for p in periods]))


def perm_p(d, *, rng, periods=K13):
    """Return the observed score, the permutation null mean and sd, and the p-value."""
    obs = score(d, periods)
    null = np.array([score(rng.permutation(d), periods) for _ in range(PERMS)])
    return obs, null.mean(), null.std(), ((null >= obs).sum() + 1) / (PERMS + 1)


def main():
    """Test both transcriptions, the D-permuted and layout nulls and each page alone."""
    rng = np.random.default_rng(seed=3301)
    lines = iddqd_lines()
    pages = [np.concatenate([np.array(ln, dtype=int) for ln in pg if ln]) for pg in lines]
    c = np.concatenate(pages)
    widths = [len(ln) for pg in lines for ln in pg if ln]
    print(f"iddqd pages 54-55: {len(c)} runes; runes per line {widths}")

    sp = scream_pages()
    cs = np.concatenate(sp)
    same = len(cs) == len(c) and bool((cs == c).all())
    print(f"scream314 71.jpg-72.jpg: {len(cs)} runes, identical to iddqd: {same}")
    if not same:
        m = min(len(cs), len(c))
        print(f"  first difference at {int(np.argmax(cs[:m] != c[:m]))}; scream314 score {score(diffs(cs, 1)):.4f}")

    d = diffs(c, 1)
    obs, mu, sd, p = perm_p(d, rng=rng)
    print(
        f"\nnull permuting D (keeps the lag-1 difference multiset), {PERMS} perms: 13k score {obs:.4f}, "
        f"null {mu:.4f} sd {sd:.4f}, z {(obs - mu) / sd:+.2f}, p {p:.4f}"
    )
    for per in (13, 39):
        o, m_, s_, pp = perm_p(d, rng=rng, periods=(per,))
        print(f"  period {per} alone: {o:.4f}, z {(o - m_) / s_:+.2f}, p {pp:.4f}")

    print("\nlayout: column IoC of D at each observed line width")
    for w in sorted(set(widths)):
        o, m_, s_, pp = perm_p(d, rng=rng, periods=(w,))
        print(f"  width {w:2d} ({widths.count(w)} lines): {o:.4f}, z {(o - m_) / s_:+.2f}, p {pp:.4f}")
    # D index i belongs to rune i+1; column = position within its line mod 13.
    pos = np.concatenate([np.arange(len(ln)) for pg in lines for ln in pg if ln])[1:]
    for label, col in (("absolute index mod 13", np.arange(len(d)) % 13), ("position in line mod 13", pos % 13)):
        vals = []
        for j in range(13):
            x = d[col == j]
            n = np.bincount(x, minlength=29)
            vals.append((n * (n - 1)).sum() / (len(x) * (len(x) - 1)) * 29)
        print(f"  13 columns by {label}: mean IoC {np.mean(vals):.4f}")

    print("\neach page alone (D within the page), permutation null on period 13")
    for name, pg in zip(("54", "55"), pages, strict=True):
        o, m_, s_, pp = perm_p(diffs(pg, 1), rng=rng, periods=(13,))
        print(f"  page {name}: {len(pg)} runes, period-13 IoC {o:.4f}, z {(o - m_) / s_:+.2f}, p {pp:.4f}")

    # The 2023 find scanned periods 1-20 on every page, so its p must be the chance of so large a maximum anywhere.
    print(f"\nlook-elsewhere: max z over every unsolved page x periods 2-20, D permuted within page, {LEE_REPS} reps")
    all_pages = [r for _, r in pagedepth.pages()]
    obs_z, null_z = [], []
    for pg in all_pages:
        dd = diffs(pg, 1)
        o = np.array([col_ioc(dd, period=p) for p in LEE_PERIODS])
        nl = np.array(
            [[col_ioc(x, period=p) for p in LEE_PERIODS] for x in (rng.permutation(dd) for _ in range(LEE_REPS))]
        )
        mu_, sd_ = nl.mean(axis=0), nl.std(axis=0)
        obs_z.append((o - mu_) / sd_)
        null_z.append((nl - mu_) / sd_)
    obs_z, null_z = np.array(obs_z), np.array(null_z)
    i, j = np.unravel_index(int(obs_z.argmax()), obs_z.shape)
    null_max = null_z.max(axis=(0, 2))
    print(
        f"  {len(all_pages)} pages; observed max z {obs_z[i, j]:+.2f} on a page of {len(all_pages[i])} runes "
        f"at period {LEE_PERIODS[j]}; null max mean {null_max.mean():+.2f}, p {((null_max >= obs_z.max()).sum() + 1) / (LEE_REPS + 1):.4f}"
    )
    for name, pg in zip(("54", "55"), pages, strict=True):
        k = next(n for n, r in enumerate(all_pages) if len(r) == len(pg) and (r == pg).all())
        z13 = obs_z[k, LEE_PERIODS.index(13)]
        print(
            f"  page {name} period 13: z {z13:+.2f}, rank {int((obs_z > z13).sum()) + 1} of {obs_z.size}; "
            f"global p of that z {((null_max >= z13).sum() + 1) / (LEE_REPS + 1):.4f}"
        )

    print(f"\nlook-elsewhere on adjacent page pairs within a segment x periods 2-20, {LEE_REPS} reps")
    segs = pagedepth.pages()
    pairs = [np.concatenate([a, b]) for (sa, a), (sb, b) in itertools.pairwise(segs) if sa == sb]
    pz, pn = [], []
    for pg in pairs:
        dd = diffs(pg, 1)
        o = np.array([col_ioc(dd, period=p) for p in LEE_PERIODS])
        nl = np.array(
            [[col_ioc(x, period=p) for p in LEE_PERIODS] for x in (rng.permutation(dd) for _ in range(LEE_REPS))]
        )
        pz.append((o - nl.mean(axis=0)) / nl.std(axis=0))
        pn.append((nl - nl.mean(axis=0)) / nl.std(axis=0))
    pz, pn = np.array(pz), np.array(pn)
    pmax = pn.max(axis=(0, 2))
    z13 = pz[-1, LEE_PERIODS.index(13)]
    print(
        f"  {len(pairs)} pairs; observed max z {pz.max():+.2f}; null max mean {pmax.mean():+.2f}, p {((pmax >= pz.max()).sum() + 1) / (LEE_REPS + 1):.4f}"
    )
    print(
        f"  pages 54-55 (last pair) period 13: z {z13:+.2f}, rank {int((pz > z13).sum()) + 1} of {pz.size}; "
        f"global p {((pmax >= z13).sum() + 1) / (LEE_REPS + 1):.4f}"
    )

    print(f"\nharmonics: per pair, base period b in 2-15 scored as mean IoC over b, 2b, 3b, 4b; {LEE_REPS} reps")
    bases = list(range(2, 16))
    hz, hn = [], []
    for pg in pairs:
        dd = diffs(pg, 1)
        o = np.array([score(dd, (b, 2 * b, 3 * b, 4 * b)) for b in bases])
        perms = [rng.permutation(dd) for _ in range(LEE_REPS)]
        nl = np.array([[score(x, (b, 2 * b, 3 * b, 4 * b)) for b in bases] for x in perms])
        hz.append((o - nl.mean(axis=0)) / nl.std(axis=0))
        hn.append((nl - nl.mean(axis=0)) / nl.std(axis=0))
    hz, hn = np.array(hz), np.array(hn)
    hmax = hn.max(axis=(0, 2))
    z13 = hz[-1, bases.index(13)]
    print(f"  observed max z {hz.max():+.2f}; null max mean {hmax.mean():+.2f}")
    print(
        f"  pages 54-55 base 13: z {z13:+.2f}, rank {int((hz > z13).sum()) + 1} of {hz.size}; "
        f"global p {((hmax >= z13).sum() + 1) / (LEE_REPS + 1):.4f}"
    )


if __name__ == "__main__":
    main()
