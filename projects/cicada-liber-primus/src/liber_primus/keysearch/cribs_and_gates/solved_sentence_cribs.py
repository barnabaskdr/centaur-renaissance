"""Round #277: every solved sentence of 20+ runes dragged over the unsolved segments, the implied key tested for a
period up to 30 (binomial z) and for an 8-rune match in the φ(prime) stream, beside permuted segments, with plants.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.cribs_and_gates.solved_sentence_cribs
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

MIN, PERIODS, GRAM, OFFSETS = 20, 30, 8, 15_000
PHI = np.array([(p - 1) % lp.N for p in lp.primes(OFFSETS + GRAM)], dtype=np.int64)
POW = lp.N ** np.arange(GRAM, dtype=np.int64)
PHI_CODES = np.lib.stride_tricks.sliding_window_view(PHI, GRAM) @ POW
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def cribs() -> list[np.ndarray]:
    """Return every solved-text sentence of the minimum length as an array of rune indices."""
    out = []
    for n, i in enumerate(lp.SOLVED_PLAIN):
        flat, runs, cur = [r for w in lp.plain_segments()[n] for r in w], [], 0
        for ch in TEXTS[i].replace("/", ""):
            if ch == ".":
                runs, cur = [*runs, cur] if cur else runs, 0
            elif ch in lp.IDX:
                cur += 1
        a = 0
        for n_ in [*runs, cur]:
            if n_ >= MIN:
                out.append(np.array(flat[a : a + n_]))
            a += n_
    return out


def drag(segs: list[np.ndarray], *, cs: list[np.ndarray]) -> tuple[float, str, int]:
    """Return the best period z, its location and the φ(prime) match count of cribs over segments."""
    best, where, phi = 0.0, "", 0
    for si, c in enumerate(segs):
        for ci, s in enumerate(cs):
            if len(c) < len(s):
                continue
            k = (np.lib.stride_tricks.sliding_window_view(c, len(s)) - s) % lp.N
            for p in range(1, min(PERIODS, len(s) - 5) + 1):
                n = len(s) - p
                z = ((k[:, p:] == k[:, :-p]).sum(axis=1) - n / lp.N) / np.sqrt(n * 28 / lp.N**2)
                j = int(np.argmax(z))
                if z[j] > best:
                    best, where = float(z[j]), f"segment {si} crib {ci} at {j} period {p}"
            for kk in (k, (-k) % lp.N):
                phi += int(np.isin(kk[:, :GRAM] @ POW, PHI_CODES).sum())
    return best, where, phi


def main() -> None:
    """Run the plants, then the crib drag on the unsolved segments and their permuted copies."""
    rng = np.random.default_rng(277)
    cs = cribs()
    ids = [i for i in lp.UNSOLVED if sum(map(len, lp.segments()[i][0])) >= MIN]
    segs = [np.array([r for w in lp.segments()[i][0] for r in w]) for i in ids]
    nulls = [np.array(dshuffle(s, rng=rng)) for s in segs]
    plant = segs[ids.index(9)].copy()
    a, b = cs[0], cs[1]
    plant[300 : 300 + len(a)] = k1.encipher(plain=list(a), k=np.array(runes("DIVINITY")), off=0)
    plant[800 : 800 + len(b)] = k1.encipher(plain=list(b), k=PHI, off=5_000)
    print(f"python {sys.version.split()[0]}; cribs {len(cs)}; segments {ids}", flush=True)
    real, nul, ctrl = drag(segs=segs, cs=cs), drag(segs=nulls, cs=cs), drag(segs=[plant], cs=cs)
    period_ok, phi_ok = ctrl[0] >= 6 and ctrl[0] > nul[0], ctrl[2] >= 1
    print(f"   control: period z {ctrl[0]:.2f} ({ctrl[1]}), phi matches {ctrl[2]}; passes {period_ok and phi_ok}")
    print(
        f"#277 period: real max z {real[0]:.2f} ({real[1]}), null max {nul[0]:.2f}; hit {real[0] >= 6 and real[0] > nul[0]}"
    )
    print(f"#277 phi(prime) 8-rune matches: real {real[2]}, null {nul[2]}; hit {real[2] >= 1 and nul[2] == 0}")


if __name__ == "__main__":
    main()
