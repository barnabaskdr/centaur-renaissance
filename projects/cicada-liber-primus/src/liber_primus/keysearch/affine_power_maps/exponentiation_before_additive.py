"""Roadmap #021.5b–#021.13 key searches under round #008's hit rule: exponentiation over Z29 before an additive key,
Liber AL II:76's cipher line, Agrippa's squares and sigil steps, progressive keys, Soyga tables, the cypherpunk
texts and four constants. A substitution before the key is searched with a model of the substituted plaintext.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.exponentiation_before_additive
"""

import itertools
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from math import gcd, isqrt

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N = lp.N
KT = lp.RAW / "keytexts"
EXPONENTS = [e for e in range(3, N - 1) if gcd(e, N - 1) == 1]
NAEQ = 11  # English Qaballa orders letters by steps of 11; on runes, the substitution r → 11r
AL_LINE = "4 6 3 8 A B K 2 4 A L G M O R 3 Y X 24 89 R P S T O V A L"
DIGITS = 10_000
SOYGA_F = [2, 2, 3, 5, 14, 2, 6, 5, 14, 15, 20, 22, 14, 8, 13, 20, 11, 8, 8, 15, 15, 15, 2]
SOYGA_ABC = "ABCDEFGHIKLMNOPQRSTUXYZ"
SOYGA_SIZE = 36
OEIS_A346223 = [12, 8, 3, 17, 17, 8, 16, 2, 16, 22, 0, 13, 19, 10, 1, 11, 15, 4, 2, 21, 3, 11, 14, 1, 16, 1, 18, 8]
KAMEA = {
    "Saturn": "4 9 2 3 5 7 8 1 6",
    "Jupiter": "4 14 15 1 9 7 6 12 5 11 10 8 16 2 3 13",
    "Mars": "11 24 7 20 3 4 12 25 8 16 17 5 13 21 9 10 18 1 14 22 23 6 19 2 15",
    "Sun": "6 32 3 34 35 1 7 11 27 28 8 30 19 14 16 15 23 24 18 20 22 21 17 13 25 29 10 9 26 12 36 5 33 4 2 31",
    "Venus": "22 47 16 41 10 35 4 5 23 48 17 42 11 29 30 6 24 49 18 36 12 13 31 7 25 43 19 37 38 14 32 1 26 44 20 "
    "21 39 8 33 2 27 45 46 15 40 9 34 3 28",
    "Mercury": "8 58 59 5 4 62 63 1 49 15 14 52 53 11 10 56 41 23 22 44 45 19 18 48 32 34 35 29 28 38 39 25 40 26 27 37 "
    "36 30 31 33 17 47 46 20 21 43 42 24 9 55 54 12 13 51 50 16 64 2 3 61 60 6 7 57",
    "Moon": "37 78 29 70 21 62 13 54 5 6 38 79 30 71 22 63 14 46 47 7 39 80 31 72 23 55 15 16 48 8 40 81 32 64 24 56 "
    "57 17 49 9 41 73 33 65 25 26 58 18 50 1 42 74 34 66 67 27 59 10 51 2 43 75 35 36 68 19 60 11 52 3 44 76 77 28 "
    "69 20 61 12 53 4 45",
}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]


@cache
def model(sub: str) -> lp.NGram:
    """Return the trigram model of the solved plaintext under a substitution: 'id', 'pow e' or 'naeq'."""
    return lp.NGram([[substitute(sub)[r] for r in s] for s in PLAIN])


@cache
def substitute(sub: str) -> tuple[int, ...]:
    """Return the rune substitution table for a named substitution (identity, NAEQ or a power)."""
    if sub == "id":
        return tuple(range(N))
    if sub == "naeq":
        return tuple(NAEQ * r % N for r in range(N))
    return tuple(pow(r, int(sub.split()[1]), N) for r in range(N))


def _work(item: tuple[str, str, str, list[int]]) -> list[tuple]:
    rule, sub, name, k = item
    m = model(sub)
    rows = []
    for i, c, cn in d2.CIPHERS:
        if rule == "stream":
            real, desc = e4.search(c=c, k=np.array(k), model=m)
            null, _ = e4.search(c=cn, k=np.array(k), model=m)
        elif rule == "skip":
            real, desc = k1.cyclic_search(c=c, k=k, model=m)
            null, _ = k1.cyclic_search(c=cn, k=k, model=m)
        else:
            real, null, desc = t21.best_f(np.array(c), k=k, model=m), t21.best_f(np.array(cn), k=k, model=m), "F rule"
        rows.append((real, null, f"{sub} | {name}", i, desc))
    return rows


def squares() -> dict[str, np.ndarray]:
    """Return Agrippa's seven kameas, checked to be magic."""
    out = {}
    for name, s in KAMEA.items():
        v = np.array([int(x) for x in s.split()])
        n = isqrt(len(v))
        m = v.reshape(n, n)
        target = n * (n * n + 1) // 2
        sums = [*m.sum(axis=0), *m.sum(axis=1), np.trace(m), np.trace(m[::-1])]
        if sorted(v) != list(range(1, n * n + 1)) or any(x != target for x in sums):
            raise ValueError(f"{name} kamea is not magic")
        out[name] = m
    return out


def square_keys(sq: dict[str, np.ndarray]) -> dict[str, list[int]]:
    """Return the key lists read from Agrippa planetary squares and sigil steps."""
    primes = np.array(lp.primes(81))
    out = {}
    for name, m in sq.items():
        n = len(m)
        reads = {
            "rows": m.ravel(),
            "columns": m.T.ravel(),
            "boustrophedon": np.concatenate([r if i % 2 == 0 else r[::-1] for i, r in enumerate(m)]),
            "diagonals": np.concatenate([np.diagonal(m[:, ::-1], offset=o)[::-1] for o in range(n - 1, -n, -1)]),
        }
        for rn, r in reads.items():
            out[f"Z7 {name} {rn} mod 29"] = [int(x) % N for x in r]
            out[f"Z7 {name} {rn} by prime index"] = [int(primes[x - 1]) % N for x in r]
    return out


def sigil_keys(sq: dict[str, np.ndarray]) -> dict[str, list[int]]:
    """Return each word's sigil on each square as its step vectors, a GP value above n² reduced modulo n²."""
    vocab = {w: [r for x in words(w) for r in x] for w in k1.PRIMERS}
    for ws in lp.plain_segments():
        for w in ws:
            if len(w) >= 3:
                vocab.setdefault(lp.latin(w), w)
    out = {}
    for name, m in sq.items():
        n = len(m)
        where = {int(m[r, c]): (r, c) for r in range(n) for c in range(n)}
        for word, w in vocab.items():
            cells = [where[(int(t21.VALUES[r]) - 1) % (n * n) + 1] for r in w]
            k = [((b[0] - a[0]) % n * n + (b[1] - a[1]) % n) % N for a, b in itertools.pairwise(cells)]
            if len(k) >= 2:
                out[f"Z7 sigil {name} {word}"] = k
    return out


def al_keys() -> dict[str, list[int]]:
    """Return the key lists from the Liber AL II:76 cipher line."""
    toks = AL_LINE.split()
    prime_idx = {p: i for i, p in enumerate(lp.primes(N))}

    def letter(t: str) -> list[int]:
        return [r for w in words(t) for r in w]

    return {
        "Z6 letters and numbers mod 29": [x for t in toks for x in ([int(t) % N] if t.isdigit() else letter(t))],
        "Z6 letters, numbers as prime indices": [
            x for t in toks for x in ([prime_idx.get(int(t), int(t) % N)] if t.isdigit() else letter(t))
        ],
        "Z6 letters only": [x for t in toks if not t.isdigit() for x in letter(t)],
        "Z6 numbers only": [int(t) % N for t in toks if t.isdigit()],
    }


def soyga(seed: list[int]) -> np.ndarray:
    """Return a Soyga table under Reeds's rule (OEIS A346223): seed row forwards then backwards, f added down."""
    key = seed + seed[::-1]
    t = np.zeros((SOYGA_SIZE, SOYGA_SIZE), int)
    t[0] = [key[n % len(key)] for n in range(SOYGA_SIZE)]
    for m in range(1, SOYGA_SIZE):
        t[m, 0] = (t[m - 1, 0] + SOYGA_F[t[m - 1, 0]]) % 23
        for n in range(1, SOYGA_SIZE):
            t[m, n] = (t[m, n - 1] + SOYGA_F[t[m - 1, n]]) % 23
    return t


def soyga_keys() -> dict[str, np.ndarray]:
    """Return the Soyga table keys, checking the rule against OEIS A346223."""
    t = soyga([SOYGA_ABC.index(x) for x in "NISRAM"])
    got = [int(t[j, d - j]) for d in range(7) for j in range(d + 1)]
    if got != OEIS_A346223:
        raise ValueError(f"Soyga rule does not reproduce OEIS A346223: {got}")
    out = {}
    for w in (*k1.PRIMERS, "NISRAM"):
        seed = [SOYGA_ABC.index(x) for x in w.replace("J", "I").replace("V", "U").replace("W", "UU")]
        t = soyga(seed)
        for rn, arr in (("rows", t), ("columns", t.T)):
            text = "".join(SOYGA_ABC[x] for x in arr.ravel())
            out[f"Z10 Soyga {w} {rn}"] = np.array([r for ws in words(text) for r in ws])
    return out


def cypherpunk() -> dict[str, str]:
    """Return the cypherpunk texts with markup stripped, keyed by name."""

    def strip(t: str) -> str:
        return re.sub(r"<[^>]+>|&\w+;", " ", t)

    phrack = (KT / "z12_phrack7_3.txt").read_text(encoding="latin-1")
    return {
        "Hughes, A Cypherpunk's Manifesto": strip((KT / "z12_cypherpunk_manifesto.html").read_text(encoding="latin-1")),
        "May, The Crypto Anarchist Manifesto": strip(
            (KT / "z12_cypherpunk_crypto-anarchy.html").read_text(encoding="latin-1")
        ),
        "The Mentor, The Conscience of a Hacker": phrack[phrack.index("Another one got caught") :],
    }


def constants() -> dict[str, int]:
    """Return π, e, φ and √2 as integers scaled by 10**(DIGITS + 5000) for their decimal and base-29 digits."""
    p = DIGITS + 5000
    s = 10 ** (p + 10)

    def arctan_inv(x: int) -> int:
        total, term, k = 0, s // x, 1
        while term:
            total += term // k if k % 4 == 1 else -(term // k)
            term //= x * x
            k += 2
        return total

    pi = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    e, term, k = 0, s, 0
    while term:
        e += term
        k += 1
        term //= k
    phi = (s + isqrt(5 * s * s)) // 2
    root2 = isqrt(2 * s * s)
    return {n: v // 10**10 for n, v in {"pi": pi, "e": e, "phi": phi, "sqrt2": root2}.items()}


def constant_keys() -> dict[str, np.ndarray]:
    """Return the digit keys of the four mathematical constants."""
    p = DIGITS + 5000
    sys.set_int_max_str_digits(0)
    out = {}
    for name, v in constants().items():
        dec = str(v)[1 : 1 + DIGITS + 1]
        out[f"Z13 {name} decimal digits"] = np.array([int(d) for d in dec[:DIGITS]])
        out[f"Z13 {name} digit pairs mod 29"] = np.array([int(dec[i : i + 2]) % N for i in range(0, DIGITS, 2)])
        frac, scale, b29 = v % 10**p, 10**p, []
        for _ in range(DIGITS):
            frac *= N
            b29.append(frac // scale)
            frac %= scale
        out[f"Z13 {name} base-29 digits"] = np.array(b29)
    return out


def plant(sub: str, k: list[int], off: int, rule: str) -> float:
    """Encipher solved segment 4's head after a substitution and return the score the same search reaches."""
    ctrl = lp.NGram([[substitute(sub)[r] for r in s] for n, s in enumerate(PLAIN) if n != 3])
    p = [substitute(sub)[r] for r in PLAIN[3][: k1.HEAD]]
    c = k1.encipher(plain=p, k=np.array(k), off=off)
    if rule == "stream":
        return e4.search(c=c, k=np.array(k), model=ctrl)[0]
    return k1.cyclic_search(c=c, k=k, model=ctrl)[0]


def run(pool: ProcessPoolExecutor, label: str, items: list[tuple], ctrl: float) -> None:
    """Run a batch of key searches in the pool and report them against the control."""
    rows = [r for rs in pool.map(_work, items, chunksize=4) for r in rs]
    k1.report(label=label, rows=rows, ctrl=ctrl)


def main() -> None:
    """Run every key family search under round #008 hit rule with controls."""
    print(f"python {sys.version.split()[0]}; hit at ≥ {k1.HIT}; exponents {EXPONENTS}")
    ctrl = k1.controls()
    sq = squares()
    nums = k1.number_lists()
    streams = k1.text_streams()
    k5 = nums["KNOW THIS squares summed"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        print(f"Z5b control: segment 4 as m^3 under K5's summed square {plant('pow 3', k5, 7, 'skip'):.3f}")
        for e in EXPONENTS:
            sub = f"pow {e}"
            run(
                pool,
                f"Z5b c = m^{e} + K5 number keys ({len(nums)})",
                [("skip", sub, n, k) for n, k in nums.items()],
                ctrl["K5"],
            )
            run(
                pool,
                f"Z5b c = m^{e} + K2 text streams ({len(streams)})",
                [("stream", sub, n, list(k)) for n, k in streams.items()],
                ctrl["K2"],
            )
        al = al_keys()
        print("Z6 keys:", {n: len(k) for n, k in al.items()})
        for sub in ("id", "naeq"):
            for rule in ("skip", "f"):
                run(
                    pool,
                    f"Z6 Liber AL II:76, {sub} substitution, {rule} rule",
                    [(rule, sub, n, k) for n, k in al.items()],
                    ctrl["K3"],
                )
        sk = square_keys(sq)
        print(f"Z7 control: segment 4 under Saturn's rows {plant('id', sk['Z7 Saturn rows mod 29'], 2, 'skip'):.3f}")
        for rule in ("skip", "f"):
            run(
                pool,
                f"Z7 kamea readings, {rule} rule ({len(sk)})",
                [(rule, "id", n, k) for n, k in sk.items()],
                ctrl["K5"],
            )
        sg = sigil_keys(sq)
        run(
            pool,
            f"Z7 sigil step keys, skip rule ({len(sg)})",
            [("skip", "id", n, k) for n, k in sg.items()],
            ctrl["K3"],
        )
        prog = {f"Z8a progressive step {a}": [a * i % N for i in range(N)] for a in range(1, N)}
        for rule in ("skip", "f"):
            run(
                pool,
                f"Z8a progressive keys, {rule} rule ({len(prog)})",
                [(rule, "id", n, k) for n, k in prog.items()],
                ctrl["K5"],
            )
        so = soyga_keys()
        print("Z10 Soyga rule reproduces OEIS A346223's first 28 terms")
        run(
            pool,
            f"Z10 Soyga tables as running keys ({len(so)})",
            [("stream", "id", n, list(k)) for n, k in so.items()],
            ctrl["K2"],
        )
        cp = {}
        lines = {}
        for name, t in cypherpunk().items():
            ws = [w for w in words(t) if w]
            for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
                for tn, k in k1.transforms(ws=w).items():
                    cp[f"Z12 {name}{direction} :: {tn}"] = k
            for ln in t.splitlines():
                r = [x for w in words(ln) for x in w]
                if 3 <= len(r) <= 60:
                    lines.setdefault(f"Z12 {name} | {lp.latin(r)[:40]}", r)
        run(
            pool,
            f"Z12 cypherpunk texts as running keys ({len(cp)})",
            [("stream", "id", n, list(k)) for n, k in cp.items()],
            ctrl["K2"],
        )
        run(
            pool,
            f"Z12 cypherpunk lines as repeating keys ({len(lines)})",
            [("skip", "id", n, k) for n, k in lines.items()],
            ctrl["K3"],
        )
        ck = constant_keys()
        print("Z13 first digits:", {n: "".join(map(str, k[:12])) for n, k in ck.items() if "decimal" in n})
        run(
            pool,
            f"Z13 constants as running keys ({len(ck)})",
            [("stream", "id", n, list(k)) for n, k in ck.items()],
            ctrl["K2"],
        )


if __name__ == "__main__":
    main()
