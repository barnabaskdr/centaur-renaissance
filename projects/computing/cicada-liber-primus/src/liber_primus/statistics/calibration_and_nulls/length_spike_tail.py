"""Round #261: whether #258's 8-rune excess is a one-length spike or the long-word tail: the log share ratio at 6-11 on
the solved and greedy bases, the residual at 8 above a line through the other lengths, bootstrapped, with tail and
spike plants.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.length_spike_tail
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

LENGTHS, FIT, BOOT, NEED = np.arange(6, 12), np.array([6, 7, 9, 10, 11]), 1000, 995


def residual(u: np.ndarray, *, b: np.ndarray) -> float:
    """Return the log share ratio at 8 above a line fitted through the other lengths."""

    def share(x: np.ndarray) -> np.ndarray:
        h = np.bincount(x, minlength=13)[:13].astype(float) + 0.5
        return h / h.sum()

    lr = np.log(share(u)[LENGTHS] / share(b)[LENGTHS])
    fit = np.polyfit(FIT, lr[FIT - 6], 1)
    return float(lr[2] - np.polyval(fit, 8))


def counts(u: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, int]:
    """Return the residual and the number of positive residuals over bootstrap resamples."""
    pos = 0
    for _ in range(BOOT):
        pos += residual(u=rng.choice(u, size=len(u)), b=rng.choice(b, size=len(b))) > 0
    return residual(u=u, b=b), pos


def main() -> None:
    """Check the tail and spike plants, then test the unsolved word lengths against both bases."""
    rng = np.random.default_rng(261)
    ws = [w for t in k1.raw_texts().values() for w in re.findall(r"[A-Z]+", t.upper())]
    greedy = np.array([len(runes(w)) for w in ws])
    bases = {"solved plaintext": np.array([len(w) for s in lp.plain_segments() for w in s]), "greedy texts": greedy}
    u = np.array([len(w) for i in lp.UNSOLVED for w in lp.segments()[i][0]])
    print(f"python {sys.version.split()[0]}; unsolved words {len(u)}", flush=True)
    tail = rng.choice(greedy, size=len(u)) + (rng.random(len(u)) < 0.35)
    spike = tail.copy()
    spike[rng.random(len(u)) < 0.06] = 8
    ok = 0
    for name, plant, want in (("tail", tail, False), ("tail with 8-rune groups", spike, True)):
        r, pos = counts(u=plant, b=greedy, rng=rng)
        good = (pos >= NEED) == want
        ok += good
        print(f"   control {name}: residual {r:+.3f}, positive in {pos} of {BOOT}; passes {good}", flush=True)
    print(f"controls passing: {ok} of 2; gate {ok == 2}", flush=True)
    found = []
    for name, b in bases.items():
        r, pos = counts(u=u, b=b, rng=rng)
        found.append(pos >= NEED)
        print(f"#261 {name}: residual at 8 {r:+.3f}, positive in {pos} of {BOOT}; spike {pos >= NEED}")
    print(f"#261 spike on both bases {all(found)}")


if __name__ == "__main__":
    main()
