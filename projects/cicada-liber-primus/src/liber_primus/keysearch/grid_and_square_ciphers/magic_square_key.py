"""The 2014 magic squares (the 1033 square on solved page 05 and the OpenPuff magicsquares.txt) as the unsolved pages'
key: each read by rows, columns and boustrophedon, mod 29, as a periodic additive key at every offset and both
signs, against the observed doublet rate 0.0066 and random keys of the same period.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.magic_square_key
"""

import random
import sys
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

N = 29
NNULL = 50
RNG = random.Random(4091)
SQUARES = lp.RAW / "cicada3301" / "assets" / "2014" / "stage07" / "magicsquares.txt"


def squares():
    """Return the magic squares parsed from the OpenPuff text file."""
    blocks, cur = [], []
    for line in SQUARES.read_text(encoding="utf-8").splitlines():
        nums = [int(x) for x in line.split() if x.isdigit()]
        if nums:
            cur.append(nums)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def readings(sq):
    """Return a square read by rows, columns and boustrophedon."""
    a = np.array(sq)
    bous = np.concatenate([r if i % 2 == 0 else r[::-1] for i, r in enumerate(a)])
    return {"rows": a.flatten(), "columns": a.T.flatten(), "boustrophedon": bous}


def best(cipher, key, model):
    """Return the best trigram score of a cipher under every offset and sign of a periodic key."""
    top = -99.0
    for sign in (1, -1):
        for off in range(len(key)):
            k = list(np.roll(key, -off))
            top = max(top, model.score(lp.decrypt(cipher=cipher, sign=sign, shift=0, key=k, interrupt=set())))
    return top


def main():
    """Compare each square reading with the observed doublet rate and random keys per segment."""
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram(plain)
    pd = Counter((s[j] - s[j - 1]) % N for s in plain for j in range(1, len(s)))
    tot = sum(pd.values())
    unsolved = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED if len(segs[i][0]) > 2}
    sq = squares()
    print(
        f"python {sys.version.split()[0]}; squares {[f'{len(s)}x{len(s[0])} sum {sum(s[0])}' for s in sq]}; null keys {NNULL}"
    )
    for si, s in enumerate(sq):
        for name, key in readings(s).items():
            key = key % N
            kd = [(key[(j + 1) % len(key)] - key[j]) % N for j in range(len(key))]
            dbl = np.mean([pd[(-d) % N] / tot for d in kd])
            scores = {i: best(c[:400], key, model) for i, c in unsolved.items()}
            print(
                f"square {si} {name:13s}: predicted doublet rate {dbl:.4f} (observed 0.0066); best trigram by segment "
                + " ".join(f"{i}:{v:.3f}" for i, v in scores.items())
            )
    for i, c in unsolved.items():
        null = [best(c[:400], np.array([RNG.randrange(N) for _ in range(25)]), model) for _ in range(NNULL)]
        print(f"null segment {i} (random period-25 keys): mean {np.mean(null):.3f}, max {np.max(null):.3f}")


if __name__ == "__main__":
    sys.exit(main())
