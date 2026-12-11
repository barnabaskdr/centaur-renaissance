"""Roadmap #027.2: whether the key restarts at each line, which makes the runes at a fixed line position plaintext plus
one constant and raises their IoC; positions 0-2 of the unsolved full lines are tested against random positions.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.line_key_reset
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import separator_width_fit as af1

POSITIONS = (0, 1, 2)
NULLS = 10_000
CONTROLS = 1000
ALPHA = 0.01 / len(POSITIONS)


def ioc(c: np.ndarray) -> np.ndarray:
    """Return the IoC × 29 of each row of rune samples."""
    n = c.shape[1]
    counts = np.stack([(c == r).sum(axis=1) for r in range(lp.N)], axis=1)
    return (counts * (counts - 1)).sum(axis=1) / (n * (n - 1)) * lp.N


def main() -> None:
    """Test the IoC at line positions 0-2 against random positions for a per-line key restart."""
    rng = np.random.default_rng(3301)
    lines, stream = [], []
    for ls in af1.pages():
        runes = [[lp.IDX[c] for c in x if c in lp.IDX] for x in ls]
        stream += [r for x in runes for r in x]
        lines += [x for x, raw in zip(runes, ls, strict=True) if raw[-1] not in aa4.ENDS and len(x) > max(POSITIONS)]
    stream_a = np.array(stream)
    words = [w for seg in lp.plain_segments() for w in seg]
    flat = np.array([r for w in words for r in w])
    starts = np.cumsum([0] + [len(w) for w in words[:-1]])
    starts = starts[starts < len(flat) - max(POSITIONS)]
    n = len(lines)
    print(f"python {sys.version.split()[0]}; full lines {n}; nulls {NULLS}; controls {CONTROLS}; level {ALPHA:.4f}")
    for j in POSITIONS:
        obs = float(ioc(np.array([[x[j] for x in lines]]))[0])
        null = ioc(stream_a[rng.integers(len(stream_a), size=(NULLS, n))])
        line = float(np.quantile(null, 1 - ALPHA))
        picks = flat[starts[rng.integers(len(starts), size=(CONTROLS, n))] + j]
        ctrl = ioc((picks + rng.integers(lp.N, size=(CONTROLS, 1))) % lp.N)
        print(
            f"AF2 position {j}: IoC {obs:.3f}; null mean {null.mean():.3f}, line {line:.3f}; restart {obs > line}; "
            f"controls mean {ctrl.mean():.3f}, power {np.mean(ctrl > line):.3f}"
        )


if __name__ == "__main__":
    main()
