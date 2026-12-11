"""The CicadaSolvers prime-coefficient differential cipher (avaster, general-solving 2026-10-21): c_n = c_{n-1} + a_n
(p_n - r) mod 29, a_n a unit from a prime stream. Doublets then mark plaintext rune r exactly, so (1) the doublet
rate equals r's share by word position; (2) a search over prime/totient streams, offsets and r should decrypt.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.prime_differential [NULLS] [DNULL]
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

N = 29
HEAD = 200
OFFSETS = 3000
NULLS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
DNULL = len(sys.argv) > 2  # permute the difference stream: keeps the doublet count
INV = np.array([0] + [pow(a, -1, N) for a in range(1, N)])


def positions(words):
    """Per rune: 0 word-initial, 1 word-internal, 2 word-final (single-rune words count as initial)."""
    out = []
    for w in words:
        out += [0] + [1] * max(len(w) - 2, 0) + ([2] if len(w) > 1 else [])
    return np.array(out)


def main():
    """Test doublet rates by word position, then search prime and totient streams for a decryption."""
    segs = lp.segments()
    pw = [w for ws in lp.plain_segments() for w in ws]
    pr, pp = np.array([r for w in pw for r in w]), positions(pw)
    uw = [w for i in lp.UNSOLVED for w in segs[i][0]]
    ur, up = np.array([r for w in uw for r in w]), positions(uw)
    dbl = np.r_[False, ur[1:] == ur[:-1]]
    print(f"python {sys.version.split()[0]}; solved plaintext runes {len(pr)}; unsolved runes {len(ur)}")
    print("position class: unsolved doublet rate (doublet ending here) | solved-plaintext share of X, G, J, B there")
    for k, name in enumerate(("word-initial", "word-internal", "word-final")):
        m = (up == k) & np.r_[False, np.ones(len(ur) - 1, bool)]
        sh = {g: float(np.mean(pr[pp == k] == lp.LATIN.index(g))) for g in ("X", "G", "J", "B")}
        print(
            f"   {name:13s}: {dbl[m].sum()}/{m.sum()} = {dbl[m].mean():.4f} | "
            + " ".join(f"{g} {v:.4f}" for g, v in sh.items())
        )

    model = lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])
    pr_list = lp.primes(OFFSETS + HEAD + 2)
    streams = {"prime": np.array(pr_list) % N, "totient": (np.array(pr_list) - 1) % N}
    for s in streams.values():
        s[s == 0] = 1
    print(f"decryption search: first {HEAD} runes per segment, offsets 0-{OFFSETS - 1}, all r, both streams")
    for i in lp.UNSOLVED:
        c = np.array([r for w in segs[i][0] for r in w])[: HEAD + 1]
        if len(c) <= HEAD:
            continue
        delta = (c[1:] - c[:-1]) % N
        best, null = (-99.0, ("", 0, "", np.empty(0, dtype=np.int64))), []
        for name, s in streams.items():
            for off in range(OFFSETS):
                base = delta * INV[s[off : off + HEAD]] % N
                cand = (base[None, :] + np.arange(N)[:, None]) % N
                sc = model.score_batch(cand)
                j = int(sc.argmax())
                if sc[j] > best[0]:
                    best = (float(sc[j]), (name, off, lp.LATIN[j], cand[j]))
        rng = np.random.default_rng(i)
        for _ in range(NULLS):
            d2 = rng.permutation(delta) if DNULL else (lambda cs: (cs[1:] - cs[:-1]) % N)(rng.permutation(c))
            top = -99.0
            for s in streams.values():
                for off in range(OFFSETS):
                    cand = ((d2 * INV[s[off : off + HEAD]] % N)[None, :] + np.arange(N)[:, None]) % N
                    top = max(top, float(model.score_batch(cand).max()))
            null.append(top)
        name, off, r, p = best[1]
        print(
            f"   segment {i}: best {best[0]:.3f} ({name}, offset {off}, r {r}); {'difference-permuted' if DNULL else 'shuffled-cipher'} null max {max(null):.3f}, mean {np.mean(null):.3f} (n {NULLS}) "
            f":: {''.join(lp.LATIN[x] for x in p[:40])}"
        )


if __name__ == "__main__":
    sys.exit(main())
