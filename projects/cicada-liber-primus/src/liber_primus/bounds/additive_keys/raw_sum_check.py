"""Round #184: a doublet check that compares the unreduced sum p ± k before mod 29 lets a doublet survive only on a
contiguous block of rune values; the 86 survivors' largest count in any cyclic block of W values, against draws from
the unsolved rune frequencies, with plants enciphered under the raw check at key ranges 17 to 23.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.raw_sum_check
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp

DRAWS, PLANTS, SURV, ALPHA = 10_000, 200, 86, 0.001
WINDOWS, RANGES, FORMS = range(15, 23), range(17, 24), ("p+k", "p-k", "k-p")


def block_max(v: np.ndarray, *, w: int) -> np.ndarray:
    """Return, per row of rune values, the largest count in any cyclic block of w consecutive indices."""
    n = np.zeros((len(v), lp.N), dtype=np.int64)
    np.add.at(n, (np.repeat(np.arange(len(v)), v.shape[1]), v.ravel()), 1)
    c = np.concatenate([n, n[:, : w - 1]], axis=1).cumsum(axis=1)
    c = np.concatenate([np.zeros((len(v), 1), dtype=np.int64), c], axis=1)
    return (c[:, w : w + lp.N] - c[:, : lp.N]).max(axis=1)


def encipher(p: np.ndarray, *, r: int, form: str, rng: np.random.Generator) -> np.ndarray:
    """Encipher a rune stream with a random key below r, redrawing the key when the raw sum repeats."""
    shift, out, prev, j = int(rng.integers(lp.N)), [], None, 0
    k = rng.integers(0, r, size=3 * len(p))
    for x in p:
        while True:
            s = x + k[j] if form == "p+k" else x - k[j] if form == "p-k" else k[j] - x
            j += 1
            if s != prev:
                break
        out.append((s + shift) % lp.N)
        prev = s
    return np.array(out)


def main() -> None:
    """Compare the survivors block concentration with random draws and with plants at key ranges 17 to 23."""
    rng = np.random.default_rng(184)
    t = time.time()
    segs = lp.segments()
    stream = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    surv = np.concatenate([s[1:][s[1:] == s[:-1]] for s in stream])
    freq = np.bincount(np.concatenate(stream), minlength=lp.N) / sum(len(s) for s in stream)
    print(
        f"python {sys.version.split()[0]}; survivors {len(surv)}; values {np.bincount(surv, minlength=lp.N).tolist()}"
    )
    null = rng.choice(lp.N, size=(DRAWS, SURV), p=freq)
    lines = {w: block_max(v=null, w=w) for w in WINDOWS}
    real = {w: int(block_max(v=surv[None, :], w=w)[0]) for w in WINDOWS}
    hits = []
    for w in WINDOWS:
        cut = float(np.quantile(lines[w], 1 - ALPHA / len(WINDOWS)))
        p = float((lines[w] >= real[w]).mean())
        hit = real[w] >= SURV - 2 and real[w] > cut
        print(
            f"   W {w}: real {real[w]} of {SURV}; null mean {lines[w].mean():.1f}, cut {cut:.0f}; p {p:.4f}{' HIT' if hit else ''}"
        )
        if hit:
            hits.append(w)
    plain = np.tile(np.array([r for ws in lp.plain_segments() for w in ws for r in w]), 8)
    gate = True
    for r in RANGES:
        w = r - 1
        cut = float(np.quantile(lines[w], 1 - ALPHA))
        found, rates = 0, []
        for _ in range(PLANTS):
            c = encipher(p=plain, r=r, form=str(rng.choice(FORMS)), rng=rng)
            d = c[1:][c[1:] == c[:-1]]
            rates.append(len(d))
            v = rng.choice(d, size=SURV, replace=len(d) < SURV)
            found += int(block_max(v=v[None, :], w=w)[0]) > cut
        print(
            f"   control R {r} (W {w}): found {found} of {PLANTS}; survivors per plant {np.mean(rates):.0f}", flush=True
        )
        gate &= found >= 0.95 * PLANTS
    print(f"power gate: {'passed' if gate else 'void'}")
    print(f"hits: {(hits if gate else 'gate failed') or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
