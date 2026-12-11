"""Round #223: the lag-1 steps 1..w and 29-w..28 (w 1-6) of the unsolved segments against the uniform share, as the
largest of twelve window z-scores against uniform multinomial draws, with power against a small-offset doublet fix.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.offset_step_windows
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

WIDTHS, DRAWS, LEVEL, EXPECTED = range(1, 7), 100_000, 0.01, 447


def zmax(counts: np.ndarray) -> np.ndarray:
    """Return the largest window z per row of a (draws, 28) array of step counts for d = 1..28."""
    n = counts.sum(axis=1, keepdims=True)
    zs = []
    for w in WIDTHS:
        share = w / 28
        sd = np.sqrt(n * share * (1 - share))
        for window in (counts[:, :w], counts[:, -w:]):
            zs.append((window.sum(axis=1, keepdims=True) - n * share) / sd)
    return np.hstack(zs).max(axis=1)


def main() -> None:
    """Compare the largest window z with uniform multinomial draws and a doublet-fix plant."""
    rng = np.random.default_rng(223)
    steps = np.concatenate([np.diff([r for w in lp.segments()[i][0] for r in w]) % lp.N for i in lp.UNSOLVED])
    counts = np.bincount(steps, minlength=lp.N)[1:]
    n = int(counts.sum())
    null = zmax(counts=rng.multinomial(n, np.full(28, 1 / 28), size=DRAWS))
    cut = float(np.quantile(null, 1 - LEVEL))
    extra = 0.81 * EXPECTED * n / 12_948
    print(
        f"python {sys.version.split()[0]}; non-zero steps {n}; zero steps {int((steps == 0).sum())}; line z {cut:.2f}"
    )
    powers = {}
    for w in WIDTHS:
        p = np.full(28, 1.0)
        p[:w] += extra / w / (n / 28)
        draws = rng.multinomial(int(n + extra), p / p.sum(), size=2000)
        powers[w] = float((zmax(counts=draws) > cut).mean())
    print(f"power by w against a fix of {extra:.0f} steps: {powers}")
    real = float(zmax(counts=counts[None, :])[0])
    pv = float((null >= real).mean())
    print(f"step counts 1..28: {counts.tolist()}")
    print(
        f"low window 1..6 {counts[:6].tolist()}, high window 23..28 {counts[-6:].tolist()}, uniform {n / 28:.1f} each"
    )
    verdict = "kept" if pv < LEVEL else "excluded" if min(powers.values()) >= 0.8 else "partly tested"
    print(f"max window z {real:.2f}; p {pv:.4f}; small-offset fix: {verdict}")


if __name__ == "__main__":
    main()
