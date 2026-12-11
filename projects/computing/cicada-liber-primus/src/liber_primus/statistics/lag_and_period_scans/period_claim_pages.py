"""Test the community claim that pages 54-55, after undoing a lag-1 ciphertext autokey, show high IoC at periods 13k.
They are the last two pages of segment 15; the difference stream c_i -/+ c_(i-1) is scored by mean column IoC (x 29)
at periods 1-60 against 2,000 shuffles of the page pair's runes and every other adjacent page pair.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.period_claim_pages
"""

import itertools

import numpy as np

from liber_primus.keysearch.page_level.page_restart_depth import pages

N = 29
PERIODS = range(1, 61)
SHUFFLES = 2000


def col_ioc(d, *, period):
    """Return the mean column IoC of a difference stream at one period."""
    vals = []
    for j in range(period):
        col = d[j::period]
        if len(col) < 2:
            continue
        counts = np.bincount(col, minlength=N)
        vals.append((counts * (counts - 1)).sum() / (len(col) * (len(col) - 1)) * N)
    return float(np.mean(vals))


def diffs(c, sign):
    """Return the lag-1 differences c_i -/+ c_(i-1) of a rune stream."""
    return (c[1:] - sign * c[:-1]) % N


def main():
    """Score pages 54-55 against 2,000 shuffles and every other adjacent page pair."""
    seg15 = [r for s, r in pages() if s == 15]
    print(f"segment 15 pages >= 50 runes: {len(seg15)}; lengths {[len(r) for r in seg15]}")
    target = np.concatenate(seg15[-2:])
    print(f"pages 54-55: {len(target)} runes, doublets {int((target[1:] == target[:-1]).sum())}")
    rng = np.random.default_rng(seed=3301)
    for sign in (1, -1):
        d = diffs(target, sign)
        obs = np.array([col_ioc(d, period=p) for p in PERIODS])
        null = np.array(
            [[col_ioc(diffs(rng.permutation(target), sign), period=p) for p in PERIODS] for _ in range(SHUFFLES)]
        )
        z = (obs - null.mean(axis=0)) / null.std(axis=0)
        p_emp = ((null >= obs).sum(axis=0) + 1) / (SHUFFLES + 1)
        print(f"\nsign {'-' if sign == 1 else '+'}: d = c_i {'-' if sign == 1 else '+'} c_(i-1)")
        for p, o, zz, pe in zip(PERIODS, obs, z, p_emp, strict=True):
            mark = " <13k" if p % 13 == 0 else ""
            if p % 13 == 0 or zz > 2.5:
                print(f"  period {p:2d}: IoC {o:.3f}  z {zz:+.2f}  p {pe:.4f}{mark}")
        k13 = [i for i, p in enumerate(PERIODS) if p % 13 == 0]
        stat = z[k13].mean()
        null_z = (null - null.mean(axis=0)) / null.std(axis=0)
        p_stat = ((null_z[:, k13].mean(axis=1) >= stat).sum() + 1) / (SHUFFLES + 1)
        print(f"  mean z over periods 13,26,39,52: {stat:+.2f}, shuffle p {p_stat:.4f}")
        print(f"  max z over all 60 periods: {z.max():+.2f} at period {PERIODS[int(z.argmax())]}")
        controls = []
        for s in sorted({s for s, _ in pages()}):
            pg = [r for ss, r in pages() if ss == s]
            for a, b in itertools.pairwise(pg):
                dd = diffs(np.concatenate([a, b]), sign)
                controls.append(np.mean([col_ioc(dd, period=p) for p in (13, 26, 39, 52)]))
        mine = obs[k13].mean()
        print(
            f"  pages 54-55 mean IoC at 13k: {mine:.4f}; rank among {len(controls)} adjacent page pairs: "
            f"{sum(c >= mine for c in controls)}"
        )


if __name__ == "__main__":
    main()
