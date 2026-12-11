"""Roadmap #002.2/#002.4 decryption of book_number_keys.py's key sources under the skip-key rule c_i = p_i + s*k_j, the
key advancing again where c_i would repeat c_(i-1); a width-4 beam over the skips, trigram-scored. Control: a solved
segment under the GP-sum key; null: permuted-difference ciphertext.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.shared_engines.skip_key_decoder
"""

import itertools
import sys

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.book_number_keys import base60_pages, gp_word_sums, hex2014

HEAD = 200
BEAM = 4
NULLS = 3


def dshuffle(c, *, rng):
    """Return the ciphertext rebuilt from its randomly permuted differences, keeping doublet count."""
    d = rng.permutation((np.diff(c)) % lp.N)
    return [int(x) for x in (c[0] + np.r_[0, np.cumsum(d)]) % lp.N]


def decrypt(c, *, k, off, sign, model):
    """Return the best trigram score and plaintext of a width-4 beam over the key's skips."""
    beams = [(0.0, off, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            opts = [((ci - sign * k[j % len(k)]) % lp.N, j + 1)]
            if i and ci != c[i - 1]:
                q = (ci - sign * k[(j + 1) % len(k)]) % lp.N
                if (q + sign * k[j % len(k)]) % lp.N == c[i - 1]:
                    opts.append((q, j + 2))
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / len(c), p


def search(c, k, model):
    """Return the best score, sign, offset and plaintext over every offset and both signs."""
    best = (-99.0, None)
    for sign in (1, -1):
        for off in range(len(k)):
            sc, p = decrypt(c, k=k, off=off, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, (sign, off, p))
    return best


def main():
    """Run the GP-sum control, then search each number source against every segment and null."""
    b60 = base60_pages()
    hx = hex2014()
    sources = {
        "base-60 bytes, pages 49-51": [x % lp.N for p in ("49", "50", "51") for x in b60[p]],
        "2014 hex string 1": [x % lp.N for x in hx[0]],
        "2014 hex string 3": [x % lp.N for x in hx[2]],
        "GP sums of solved plaintext words": [x % lp.N for x in gp_word_sums()],
    }
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]

    # Control: segment 4 (index 3 of plain_segments), model trained without it.
    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = sources["GP sums of solved plaintext words"]
    ctrl_plain = plain[3][:HEAD]
    rate = 0.81
    out, j = [], 100
    for pr in ctrl_plain:
        c = (pr + k[j % len(k)]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < rate:
            c = (pr + k[j % len(k)]) % lp.N
            j += 1
        out.append(c)
    sc, (sign, off, p) = search(out, k, ctrl_model)
    agree = float(np.mean(np.array(p) == np.array(ctrl_plain)))
    print(
        f"control: segment 4 head under GP-sum key, offset 100, skip rate {rate}: recovered sign {sign} offset {off}, "
        f"score {sc:.3f}, rune agreement {agree:.3f}, doublets {sum(a == b for a, b in itertools.pairwise(out))}"
    )

    model = lp.NGram(plain)
    segs = lp.segments()
    rng = np.random.default_rng(seed=3301)
    for name, k in sources.items():
        print(f"\n{name} (len {len(k)})")
        for i in lp.UNSOLVED:
            c = [r for w in segs[i][0] for r in w][:HEAD]
            if len(c) < HEAD:
                continue
            sc, (sign, off, p) = search(c, k, model)
            null = [search(dshuffle(c, rng=rng), k, model)[0] for _ in range(NULLS)]
            print(
                f"  segment {i}: best {sc:.3f} (sign {sign:+d}, offset {off}); difference-permuted null max {max(null):.3f} "
                f":: {lp.latin(p[:30])}"
            )


if __name__ == "__main__":
    sys.exit(main())
