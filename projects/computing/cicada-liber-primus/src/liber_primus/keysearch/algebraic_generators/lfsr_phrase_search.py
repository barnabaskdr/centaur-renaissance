"""Round #244: #008.6's phrases at every matching run of word lengths in the unsolved segments; Berlekamp-Massey over
GF(29) on each key fragment; a fragment of n runes with linear complexity at most n // 2 - 3 extends by its
recurrence and decodes the next 200 runes under the skip rule, beside the permuted segment, with five plants.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.lfsr_phrase_search
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

MARGIN, SPAN, PLANTS, GATE = 3, 200, 5, 4
CRIBS = {p: [w for w in words(p) if w] for p in k1.PHRASES}
PLAIN = [list(ws) for ws in lp.plain_segments()]
HELD = lp.NGram([[r for w in s for r in w] for n, s in enumerate(PLAIN) if n != 3])


def bm(s: list[int]) -> tuple[int, list[int]]:
    """Return the linear complexity of s over GF(29) and its connection polynomial (Berlekamp-Massey)."""
    c, b, n_l, m, bb = [1], [1], 0, 1, 1
    for n in range(len(s)):
        d = (s[n] + sum(c[i] * s[n - i] for i in range(1, n_l + 1))) % lp.N
        if d == 0:
            m += 1
            continue
        coef = d * pow(bb, -1, lp.N) % lp.N
        t = c[:]
        c = c + [0] * (len(b) + m - len(c))
        for i, x in enumerate(b):
            c[i + m] = (c[i + m] - coef * x) % lp.N
        if 2 * n_l <= n:
            n_l, b, bb, m = n + 1 - n_l, t, d, 1
        else:
            m += 1
    return n_l, c


def extend(s: list[int], *, c: list[int], n_l: int, n: int) -> list[int]:
    """Extend a key fragment to n runes by its linear recurrence over GF(29)."""
    out = list(s)
    while len(out) < n:
        out.append(-sum(c[i] * out[-i] for i in range(1, n_l + 1)) % lp.N)
    return out


def scan(
    ws: list[list[int]], model: lp.NGram, cribs: dict[str, list[list[int]]]
) -> list[tuple[float, str, tuple[str, int, int]]]:
    """Return (score, description, placement key) for every candidate placement in a word list."""
    flat = [r for w in ws for r in w]
    starts = np.cumsum([0] + [len(w) for w in ws])
    lens = [len(w) for w in ws]
    out = []
    for name, cw in cribs.items():
        need, p = [len(w) for w in cw], [r for w in cw for r in w]
        n = len(p)
        for j in range(len(ws) - len(cw) + 1):
            if lens[j : j + len(cw)] != need:
                continue
            at = int(starts[j])
            for sign in (1, -1):
                frag = [sign * (c - q) % lp.N for c, q in zip(flat[at : at + n], p, strict=True)]
                n_l, poly = bm(s=frag)
                if n_l > n // 2 - MARGIN:
                    continue
                c = flat[at : at + SPAN]
                sc, dec = decrypt(c, k=extend(s=frag, c=poly, n_l=n_l, n=2 * len(c) + 2), off=0, sign=sign, model=model)
                out.append(
                    (sc, f"{name} sign {sign:+d} rune {at} L {n_l} of {n} :: {lp.latin(dec[:30])}", (name, j, sign))
                )
    return out


def placements(ws: list[list[int]]) -> int:
    """Count the places where a crib phrase matches the word lengths of a segment."""
    lens = [len(w) for w in ws]
    return sum(
        lens[j : j + len(cw)] == [len(w) for w in cw] for cw in CRIBS.values() for j in range(len(ws) - len(cw) + 1)
    )


def plant(rng: np.random.Generator) -> float:
    """Plant an LFSR-keyed crib in solved text and return the score the search recovers."""
    name = str(rng.choice([n for n, cw in CRIBS.items() if sum(map(len, cw)) // 2 - MARGIN >= 3]))
    n = sum(map(len, CRIBS[name]))
    deg = int(rng.integers(3, min(6, n // 2 - MARGIN) + 1))
    taps = [1] + [int(x) for x in rng.integers(0, lp.N, size=deg - 1)] + [int(rng.integers(1, lp.N))]
    key = extend(s=[int(x) for x in rng.integers(1, lp.N, size=deg)], c=taps, n_l=deg, n=4 * SPAN)
    ws = PLAIN[3][:10] + CRIBS[name] + PLAIN[3][10:]
    at = sum(map(len, PLAIN[3][:10]))
    flat = k1.encipher(plain=[r for w in ws for r in w][at:], k=np.array(key), off=0)
    cut = [len(w) for w in ws[10:]]
    cw = [flat[sum(cut[:i]) : sum(cut[: i + 1])] for i in range(len(cut))]
    hits = scan(ws=cw, model=HELD, cribs={name: CRIBS[name]})
    best = max((h[0] for h in hits if h[2][1] == 0), default=-99.0)
    print(f"   control {name} degree {deg}: {best:.3f}", flush=True)
    return best


def main() -> None:
    """Run the plants, then the Berlekamp-Massey phrase search on the unsolved segments and nulls."""
    rng = np.random.default_rng(244)
    segs = {i: lp.segments()[i][0] for i in lp.UNSOLVED}
    total = sum(placements(ws=ws) for ws in segs.values())
    print(
        f"python {sys.version.split()[0]}; placements {total}; signs 2; chance candidates about "
        f"{2 * total * float(lp.N) ** (-2 * MARGIN):.2g}",
        flush=True,
    )
    found = sum(plant(rng=rng) >= k1.HIT for _ in range(PLANTS))
    passed = found >= GATE
    print(f"controls reaching the line: {found} of {PLANTS}; control passes {passed}", flush=True)
    rows = []
    for i, ws in segs.items():
        flat = [r for w in ws for r in w]
        sh = dshuffle(np.array(flat), rng=rng)
        cut = np.cumsum([0] + [len(w) for w in ws])
        wn = [sh[cut[a] : cut[a + 1]] for a in range(len(ws))]
        real = {h[2]: h for h in scan(ws=ws, model=d2.MODEL, cribs=CRIBS)}
        null = {h[2]: h for h in scan(ws=wn, model=d2.MODEL, cribs=CRIBS)}
        print(f"   segment {i}: real candidates {len(real)}, null candidates {len(null)}", flush=True)
        for key in real.keys() | null.keys():
            rows.append(
                (
                    real[key][0] if key in real else -99.0,
                    null[key][0] if key in null else -99.0,
                    key[0],
                    i,
                    real[key][1] if key in real else "(null only)",
                )
            )
    if rows:
        k1.report(
            label=f"#244 LFSR by Berlekamp-Massey on cribs ({len(rows)} candidates)",
            rows=rows,
            ctrl=k1.HIT if passed else -99.0,
        )
    else:
        print("#244: no real or null candidate", flush=True)


if __name__ == "__main__":
    main()
