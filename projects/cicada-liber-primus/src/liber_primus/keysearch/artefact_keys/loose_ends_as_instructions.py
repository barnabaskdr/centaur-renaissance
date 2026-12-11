"""Roadmap #013: 3301's loose ends read as instructions. #013.1 tests each rune as LP2's interrupter by its ciphertext
share. #013.2 runs new readings of the P.S. number, the page-15 square, the base-60 pages and 9133 through round
#008's repeating-key, keystream and seed families under its committed rule.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.loose_ends_as_instructions
"""

import functools
import operator
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import alberti_disk as la
from liber_primus.bounds.other_ciphers import alternative_groups as n1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import book_number_keys as b_keys
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N = lp.N
Z = 3.29  # two-sided 99.9% normal quantile, as in round #011's fixed-rune check
NAMED = lp.RUNES.index("ᚹ")  # Gematria value 19, the prime the 2014 whitespace sequence skips
START = 9133
STREAM_LEN = 5000


def q1() -> None:
    """Test each rune as an interrupter by its share of the unsolved ciphertext against English."""
    c, _ = s1.unsolved()
    obs = np.bincount(c, minlength=N) / len(c)
    pp, _ = la.english_text()
    texts = {"P&P": np.bincount(pp, minlength=N) / len(pp)}
    texts["solved English"] = np.bincount(n1.solved_english(), minlength=N) / len(n1.solved_english())
    print(f"Q1: unsolved runes {len(c)}; a rune left in clear should take q + (1 - q)/29 of the ciphertext")
    passed = []
    for r in range(N):
        zs = []
        for q in texts.values():
            pred = q[r] + (1 - q[r]) / N
            zs.append((obs[r] - pred) / np.sqrt(pred * (1 - pred) / len(c)))
        ok = all(abs(z) <= Z for z in zs)
        if ok:
            passed.append(r)
        mark = " (named in advance)" if r == NAMED else ""
        print(
            f"   {lp.RUNES[r]} {lp.LATIN[r]:>2}{mark}: observed {obs[r]:.4f}, predicted P&P {texts['P&P'][r] + (1 - texts['P&P'][r]) / N:.4f}, "
            f"z {zs[0]:+.1f} / {zs[1]:+.1f}{'; PASSES' if ok else ''}"
        )
    print(f"Q1 runes passing under both texts: {[lp.RUNES[r] for r in passed] or 'none'}")


def ps_lines() -> list[str]:
    """Return the digit lines of the P.S. number block."""
    text = (k1.RAW / "cicada3301" / "hints_never_used.md").read_text(encoding="utf-8")
    block = text[text.index("    P.S. ") : text.index("The P.S. string")]
    return [ln for ln in (re.sub(r"\D", "", x) for x in block.splitlines()) if ln]


def base(n: int, b: int) -> list[int]:
    """Return the digits of an integer in a base, most significant first."""
    out = []
    while n:
        n, d = divmod(n, b)
        out.append(d)
    return out[::-1]


def columns(rows: list[str], *, upward: bool) -> list[int]:
    """Return the digits of a row list read column by column, downwards or upwards."""
    rows = rows[::-1] if upward else rows
    return [int(r[j]) for j in range(max(len(r) for r in rows)) for r in rows if j < len(r)]


def spiral(m: np.ndarray, *, corner: int, clockwise: bool) -> list[int]:
    """Return a square's entries in a spiral from one corner, outside in."""
    m = np.rot90(m, k=corner)
    if not clockwise:
        m = m.T
    out = []
    while m.size:
        out += list(m[0])
        m = np.rot90(m[1:], k=1)
    return [int(x) for x in out]


def is_prime(n: int) -> bool:
    """Return whether an integer is prime, by trial division."""
    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))


def number_lists() -> dict[str, list[int]]:
    """Return #013.2's repeating keys, reduced mod 29."""
    lines = ps_lines()
    ps = int("".join(lines))
    out: dict[str, list[int]] = {
        "P.S. base 29, most significant first": base(n=ps, b=N),
        "P.S. base 29, least significant first": base(n=ps, b=N)[::-1],
        "P.S. matrix columns, downward": columns(rows=lines, upward=False),
        "P.S. matrix columns, upward": columns(rows=lines, upward=True),
        **{f"P.S. line {i + 1}": [int(d) for d in ln] for i, ln in enumerate(lines)},
        "9133 digits": [9, 1, 3, 3],
    }
    sq = np.array(b_keys.SQ15).reshape(4, 4)
    for corner in range(4):
        for cw in (True, False):
            out[f"page-15 square spiral, corner {corner}, {'clockwise' if cw else 'anticlockwise'}"] = spiral(
                m=sq, corner=corner, clockwise=cw
            )
    out["page-15 square by columns"] = [int(x) for x in sq.T.ravel()]
    pr = [3301 - x for x in b_keys.SQ15 if is_prime(3301 - x)]
    primes = lp.primes(500)
    out["page-15 primes 3301 - x"] = pr
    out["page-15 prime indices"] = [primes.index(p) for p in pr]
    b60 = functools.reduce(operator.iadd, (b_keys.base60_pages()[p] for p in sorted(b_keys.base60_pages())), [])
    bits = "".join(f"{b:08b}" for b in b60)
    out["base-60 pages joined, mod"] = b60
    out["base-60 pages joined, reject"] = [b for b in b60 if b < 232]
    out["base-60 pages joined, 5-bit reject"] = [
        v for v in (int(bits[i : i + 5], 2) for i in range(0, len(bits) - 4, 5)) if v < N
    ]
    return {k: [x % N for x in v] for k, v in out.items() if v}


def streams() -> dict[str, np.ndarray]:
    """Return the prime key streams from index 9133 and from the prime 9133."""
    primes = np.array(lp.primes(START + STREAM_LEN + 2000), dtype=np.int64)
    out = {}
    for name, i in (("from index 9133", START), ("from the prime 9133", int(np.searchsorted(primes, START)))):
        p = primes[i : i + STREAM_LEN]
        out[f"primes {name}"] = p % N
        out[f"phi(prime) {name}"] = (p - 1) % N
    return out


def seeds() -> list[bytes]:
    """Return the seed byte strings from the base-60 pages and the P.S. number."""
    ps = int("".join(ps_lines()))
    b60 = bytes(functools.reduce(operator.iadd, (b_keys.base60_pages()[p] for p in sorted(b_keys.base60_pages())), []))
    return [b60, ps.to_bytes((ps.bit_length() + 7) // 8, "big"), "".join(ps_lines()).encode()]


def main() -> None:
    """Run the interrupter test, then the number-list, stream and seed searches."""
    print(f"python {sys.version.split()[0]}; segments {len(k1.d2.CIPHERS)} (200-rune heads); hit at ≥ {k1.HIT}")
    q1()
    nl, ss, sd = number_lists(), streams(), seeds()
    print(f"Q2: repeating keys {len(nl)}, keystreams {len(ss)}, seeds {len(sd)}; e4 window {e4.SPAN}")
    for k, v in nl.items():
        print(f"   {k}: length {len(v)}, head {v[:12]}")
    ctrl = k1.controls()
    print(f"controls: {ctrl}", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, nl.items()) for r in rs]
        k1.report(label=f"Q2 K5 loose ends as repeating keys ({len(nl)})", rows=rows, ctrl=ctrl["K5"])
        rows = [r for rs in pool.map(k1._work_stream, ss.items()) for r in rs]
        k1.report(label=f"Q2 K2 prime streams from 9133 ({len(ss)})", rows=rows, ctrl=ctrl["K2"])
        rows = [r for rs in pool.map(k1._work_seed, sd) for r in rs]
        k1.report(label=f"Q2 K6 loose ends as seeds ({len(sd)})", rows=rows, ctrl=ctrl["K6"])


if __name__ == "__main__":
    main()
