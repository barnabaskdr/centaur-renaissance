"""Blind search over the solved-page cipher family, on solved then unsolved segments, against a shuffled-rune null:
affine shift (plain = s*c + b), periodic Vigenere (period 1-20, hill-climbed) and fixed key streams (totient of
primes, primes, totient of n, n, Fibonacci) with offset and direction; interrupters are decided by beam search.
Usage: lab.py run cicada-liber-primus liber_primus.core.cipher_family_search --part PART --reps REPS
"""

import argparse
import random
import time

import numpy as np

from liber_primus.core import gematria as lp

TRUE = {0: "affine s=-1 b=28", 3: "affine s=-1 b=2", 1: "vig L=8", 5: "vig L=13", 16: "stream totient-primes"}
MAX_PERIOD = 20
OFFSETS = 20
BEAM = 8


def seg_flat(segs, *, i):
    """Return one segment as a flat rune list."""
    return [r for w in segs[i][0] for r in w]


def _plain_model():
    segs = lp.segments()
    out = [seg_flat(segs, i=i) for i, m in lp.KNOWN.items() if m.name == "plain"]
    out += [
        lp.decrypt(seg_flat(segs, i=i), sign=-1, shift=28 + m.shift, key=None, interrupt=set())
        for i, m in lp.KNOWN.items()
        if m.name == "atbash"
    ]
    return lp.NGram(out)


PLAIN_MODEL = _plain_model()


def known_plain(segs, *, i):
    """Return a solved segment plaintext by undoing its known cipher (Atbash, Vigenere or totient)."""
    m = lp.KNOWN[i]
    flat = seg_flat(segs, i=i)
    if m.name == "plain":
        return flat
    if m.name == "atbash":
        return lp.decrypt(flat, sign=-1, shift=28 + m.shift, key=None, interrupt=set())
    if m.name == "vig":
        key = [
            lp.LATIN.index(x)
            for x in {"DIVINITY": "D I U I N I T Y", "FIRFUMFERENFE": "F I R F U M F E R E N F E"}[m.key].split()
        ]
    else:
        key = lp.key_stream(len(flat), kind="totient")
    return lp.beam_decrypt(flat, sign=1, shift=0, key=key, model=PLAIN_MODEL, width=64)[0]


def streams(n):
    """Return the fixed key streams (totient of primes, primes, totient of n, n, Fibonacci)."""
    pr = lp.primes(n + OFFSETS)
    fib = [0, 1]
    while len(fib) < n + OFFSETS:
        fib.append(fib[-1] + fib[-2])
    return {
        "totient-primes": [lp.phi(p) for p in pr],
        "primes": pr,
        "totient-n": [lp.phi(k) for k in range(1, n + OFFSETS + 1)],
        "naturals": list(range(n + OFFSETS)),
        "fibonacci": fib,
    }


def hill_climb(cipher, *, sign, period, model):
    """Fit a periodic key to a ciphertext by hill-climbing on the n-gram score."""
    c = np.asarray(cipher)
    base = (sign * c) % lp.N
    inter = set()
    for _ in range(3):
        keep = np.array([i not in inter for i in range(len(c))])
        col = np.full(len(c), -1)
        col[keep] = np.arange(keep.sum()) % period
        key = np.zeros(period, dtype=int)
        for k in range(period):
            m = col == k
            if m.any():
                key[k] = int(np.argmax([model.lu[(base[m] - v) % lp.N].sum() for v in range(lp.N)]))
        plain = np.where(keep, (base - key[np.maximum(col, 0)]) % lp.N, lp.F)
        for _ in range(3):
            for k in range(period):
                m = col == k
                cand = np.tile(plain, (lp.N, 1))
                cand[:, m] = (base[m][None, :] - np.arange(lp.N)[:, None]) % lp.N
                key[k] = int(np.argmax(model.score_batch(cand)))
                plain[m] = (base[m] - key[k]) % lp.N
        _, new_inter = lp.beam_decrypt(cipher, sign=sign, shift=0, key=list(key), model=model, width=BEAM)
        if new_inter == inter:
            break
        inter = new_inter
    plain, _ = lp.beam_decrypt(cipher, sign=sign, shift=0, key=list(key), model=model, width=BEAM)
    return model.score(plain), plain, key


def run_family(cipher, *, model, st):
    """Return [(score, label, plain)] for every variant of the family on one cipher stream."""
    out = []
    c = np.asarray(cipher)
    cand = np.array([(s * c + b) % lp.N for s in (1, -1) for b in range(lp.N)])
    for (s, b), sc, p in zip(
        [(s, b) for s in (1, -1) for b in range(lp.N)], model.score_batch(cand), cand, strict=False
    ):
        out.append((float(sc), f"affine s={s} b={b}", list(p)))
    for sign in (1, -1):
        for period in range(1, min(MAX_PERIOD, len(cipher) // 20) + 1):
            sc, p, key = hill_climb(cipher, sign=sign, period=period, model=model)
            out.append((sc, f"vig L={period} s={sign} key={lp.latin(key)}", p))
    for name, stream in st.items():
        for off in range(OFFSETS):
            for d in (1, -1):
                for sign in (1, -1):
                    key = [(d * x) % lp.N for x in stream[off : off + len(cipher)]]
                    p, _ = lp.beam_decrypt(cipher, sign=sign, shift=0, key=key, model=model, width=BEAM)
                    out.append((model.score(p), f"stream {name} off={off} d={d} s={sign}", p))
    return out


def best_by_kind(res):
    """Return the best-scoring result for each family kind."""
    kinds = {}
    for sc, label, p in res:
        k = label.split(" s=")[0].split(" off=")[0] if label.startswith("stream") else label.split()[0]
        if k not in kinds or kinds[k][0] < sc:
            kinds[k] = (sc, label, p)
    return kinds


def null_max(cipher, model, st, reps, rng):
    """Return the best family score on each of reps shuffled copies of the ciphertext."""
    out = []
    for _ in range(reps):
        sh = cipher[:]
        rng.shuffle(sh)
        out.append(max(r[0] for r in run_family(sh, model=model, st=st)))
    return out


def main():
    """Run the family search on the solved or unsolved segments and compare with the shuffled null."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["solved", "unsolved"], required=True)
    ap.add_argument("--reps", type=int, required=True)
    args = ap.parse_args()
    rng = random.Random(3301)
    segs = lp.segments()
    plains = {i: known_plain(segs, i=i) for i in lp.KNOWN}
    st = streams(max(len(seg_flat(segs, i=i)) for i in range(len(segs))))
    print(
        f"family: affine 58, vig periods 1-{MAX_PERIOD} x 2 signs (hill-climb), streams {list(st)} x {OFFSETS} offsets x 2 x 2; beam {BEAM}"
    )
    targets = list(TRUE) if args.part == "solved" else lp.UNSOLVED
    for i in targets:
        t0 = time.time()
        cipher = seg_flat(segs, i=i)
        train = [p for j, p in plains.items() if j != i]
        model = lp.NGram(train)
        ref = model.score(plains[i]) if i in plains else float("nan")
        res = sorted(run_family(cipher, model=model, st=st), key=lambda r: -r[0])
        nulls = null_max(cipher, model, st, args.reps, rng)
        raw = model.score(cipher)
        print(
            f"\nseg {i} runes {len(cipher)} pages {segs[i][1]} variants {len(res)} raw-cipher score {raw:.3f}"
            f" known-plaintext score {ref:.3f} null max {min(nulls):.3f}-{max(nulls):.3f} (n={len(nulls)})"
        )
        for sc, label, p in res[:3]:
            print(f"  top {sc:.3f} {label} :: {lp.latin(p[:60])}")
        for k, (sc, label, _) in sorted(best_by_kind(res).items(), key=lambda kv: -kv[1][0]):
            print(f"  best {k:28s} {sc:.3f} ({label})")
        if i in TRUE:
            agree = sum(a == b for a, b in zip(res[0][2], plains[i], strict=False)) / len(cipher)
            print(f"  true family member: {TRUE[i]}; top variant rune agreement with known plaintext {agree:.3f}")
        print(f"  time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
