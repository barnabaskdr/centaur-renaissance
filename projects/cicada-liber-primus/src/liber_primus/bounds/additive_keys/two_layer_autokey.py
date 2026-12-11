"""Two layers: x = p + k (additive key), then ciphertext autokey c_i = c_(i-1) + x_i. Can an additive layer give the
unsolved pages' difference stream x, and does cipher_family_search.py's family find text in x? Run on a synthetic
two-layer encryption of a solved section, then on each unsolved segment against shuffles.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.two_layer_autokey
"""

import random
import sys
import time
from collections import Counter

import numpy as np
from scipy.optimize import nnls

from liber_primus.core import cipher_family_search as search
from liber_primus.core import gematria as lp

N = lp.N
REPS = 5
rng = random.Random(3302)
segs = lp.segments()


def diffs(s):
    """Return the lag-1 differences mod 29 of a rune sequence."""
    return [(s[j] - s[j - 1]) % N for j in range(1, len(s))]


def bound():
    """Print the best-fit bound on the key-difference distribution for the unsolved difference stream."""
    plain = [r for ws in lp.plain_segments() for w in ws for r in w]
    pu = np.array([Counter(plain)[k] for k in range(N)], dtype=float)
    pu /= pu.sum()
    x = [d for i in lp.UNSOLVED for d in diffs([r for w in segs[i][0] for r in w])]
    obs = np.array([Counter(x)[k] for k in range(N)], dtype=float)
    n = obs.sum()
    M = np.array([[pu[(b - a) % N] for a in range(N)] for b in range(N)])
    w = 1 / np.sqrt(np.maximum(obs, 1) / n)
    dk, _ = nnls(np.vstack([M * w[:, None], 1e3 * np.ones(N)]), np.concatenate([obs / n * w, [1e3]]))
    pred = M @ dk
    print(
        f"== additive layer under autokey: rarest plaintext rune share {pu.min():.4f} ({lp.LATIN[int(pu.argmin())]}); "
        f"x zero share observed {obs[0] / n:.4f}; best-fit key distribution predicts {pred[0]:.4f}, "
        f"chi-square {float(np.sum((obs - n * pred) ** 2 / (n * pred))):.1f} (df 28, 5% about 40.3)"
    )


def attack(label, *, x, model, st, reps):
    """Search the key families on a difference stream and compare the top score with shuffle nulls."""
    t0 = time.time()
    res = sorted(search.run_family(x, model=model, st=st), key=lambda r: -r[0])
    nulls = search.null_max(x, model, st, reps, rng)
    sc, lab, p = res[0]
    print(
        f"{label}: runes {len(x)}; top {sc:.3f} {lab}; null max {min(nulls):.3f} to {max(nulls):.3f} (n {reps}); "
        f"{'ABOVE NULL' if sc > max(nulls) else 'within null'}; {time.time() - t0:.0f} s :: {lp.latin(p[:40])}"
    )
    return res


def main():
    """Run the bound, the synthetic two-layer reproduction and the attack on each unsolved segment."""
    bound()
    plains = {i: search.known_plain(segs, i=i) for i in lp.KNOWN}
    st = search.streams(max(len(search.seg_flat(segs, i=i)) for i in range(len(segs))))
    # Reproduction: section 16's plaintext under phi(primes) offset 3, then autokey; the model never sees section 16.
    p16 = plains[16]
    key = [x % N for x in st["totient-primes"][3 : 3 + len(p16)]]
    xs = [(a + k) % N for a, k in zip(p16, key, strict=False)]
    c, prev = [], 0
    for v in xs:
        prev = (prev + v) % N
        c.append(prev)
    model = lp.NGram([p for j, p in plains.items() if j != 16])
    res = attack("synthetic two-layer (section 16)", x=diffs(c), model=model, st=st, reps=2)
    agree = sum(a == b for a, b in zip(res[0][2], p16[1:], strict=False)) / (len(p16) - 1)
    print(f"   top variant agreement with the true plaintext {agree:.3f}")
    model = lp.NGram(list(plains.values()))
    for i in lp.UNSOLVED:
        s = [r for w in segs[i][0] for r in w]
        if len(s) > 100:
            attack(f"unsolved segment {i}", x=diffs(s), model=model, st=st, reps=REPS)


if __name__ == "__main__":
    sys.exit(main())
