"""Roadmap #006.7: where the unsolved pages' surviving doublets sit, against four ways a doublet-avoidance step could
let about a fifth through: a Latin-letter-space check, a check skipped at line or page breaks, and drift over the
book. Each is a permutation test at p < 0.0125 (four tests) at predicted power.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.surviving_doublet_positions
"""

import numpy as np

from liber_primus.core import gematria as lp

SHUFFLES = 10_000
ALPHA = 0.0125
MULTI = {lp.LATIN.index(x) for x in ("TH", "EO", "NG", "OE", "AE", "IA", "EA")}


def pairs() -> list[tuple[int, int, bool, bool, int]]:
    """(rune a, rune b, line break between, page break between, pair index) for adjacent runes within each segment."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for si, seg in enumerate(body.split("$")[:-1]):
        if si not in lp.UNSOLVED:
            continue
        prev, line, page = None, False, False
        for ch in seg:
            if ch in lp.IDX:
                if prev is not None:
                    out.append((prev, lp.IDX[ch], line, page, len(out)))
                prev, line, page = lp.IDX[ch], False, False
            elif ch == "/":
                line = True
            elif ch == "%":
                page = line = True
    return out


def main() -> None:
    """Run the four permutation tests of surviving doublet places and print their powers."""
    rng = np.random.default_rng(3301)
    pr = pairs()
    a = np.array([p[0] for p in pr])
    b = np.array([p[1] for p in pr])
    line = np.array([p[2] for p in pr])
    page = np.array([p[3] for p in pr])
    dbl = a == b
    n, d = len(pr), int(dbl.sum())
    rate = d / n
    print(f"adjacent pairs within unsolved segments {n}; doublets {d} ({rate:.4f}); 1/29 = {1 / lp.N:.4f}")
    flat = np.concatenate([a, b[-1:]])
    freq = np.bincount(flat, minlength=lp.N) / len(flat)

    multi = np.isin(a, list(MULTI))
    obs = int((dbl & multi).sum())
    exp_null = d * freq[list(MULTI)].sum()
    print("\n== Latin-space check: survivors on multi-letter runes (TH EO NG OE AE IA EA)")
    print(
        f"   null share {freq[list(MULTI)].sum():.3f} → expected {exp_null:.1f} of {d}; the mechanism predicts all {d}"
    )
    sims = [int((rng.permutation(dbl) & multi).sum()) for _ in range(SHUFFLES)]
    p = (sum(s >= obs for s in sims) + 1) / (SHUFFLES + 1)
    print(f"   observed {obs}; permutation p {p:.4f} → {'MECHANISM SUPPORTED' if p < ALPHA else 'not supported'}")

    for name, mask in (("line", line), ("page", page)):
        k = int(mask.sum())
        obs = int((dbl & mask).sum())
        pred = k / lp.N  # every would-be doublet at a break survives under the mechanism
        sims = np.array([int((rng.permutation(dbl) & mask).sum()) for _ in range(SHUFFLES)])
        crit = int(np.quantile(sims, 1 - ALPHA)) + 1
        power = 1 - sum(np.random.default_rng(7).binomial(k, 1 / lp.N, 10_000) < crit) / 10_000
        p = (int((sims >= obs).sum()) + 1) / (SHUFFLES + 1)
        print(f"\n== Check skipped at {name} breaks: {k} pairs straddle one")
        print(
            f"   null expectation {k * rate:.1f}; mechanism predicts {pred:.1f}; critical count {crit}, power {power:.3f}"
        )
        print(f"   observed {obs}; permutation p {p:.4f} → {'MECHANISM SUPPORTED' if p < ALPHA else 'not supported'}")

    print("\n== Drift over the book: |Pearson r| of doublet counts per tenth of the pairs against the tenth")
    idx = np.arange(n)
    pos = idx[dbl]

    def drift(lbl: np.ndarray) -> float:
        q = idx[lbl]
        halves = np.array_split(np.arange(n), 10)
        counts = np.array([np.isin(h, q).sum() for h in halves])
        return float(abs(np.corrcoef(np.arange(10), counts)[0, 1]))

    obs = drift(dbl)
    sims = [drift(rng.permutation(dbl)) for _ in range(2000)]
    p = (sum(s >= obs for s in sims) + 1) / 2001
    per_tenth = [int(np.isin(h, pos).sum()) for h in np.array_split(np.arange(n), 10)]
    print(
        f"   doublets per tenth of the book {per_tenth}; |r| {obs:.3f}; permutation p {p:.4f} → "
        f"{'DRIFT' if p < ALPHA else 'no drift'}"
    )


if __name__ == "__main__":
    main()
