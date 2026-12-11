"""Round #589: Perl Math::Random 0.72 (randlib's L'Ecuyer–Côté generator after random_set_seed_from_phrase, then
random_uniform_integer(n, 0, 28)) and Java SHA1PRNG (setSeed before first use, nextInt(29)) on #324's seeds, through
the skip beam on every key.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.phrase_seeded_generators
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.java_php_generators import signed, text
from liber_primus.keysearch.prng_era_generators.python_seed_streams import INTS, LENGTH
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

M1, M2, A1, A2, TWOP30 = 2147483563, 2147483399, 40014, 40692, 1 << 30
# phrtsd's table, compiled with PHRTSD_ORIG (Makefile.PL); a character outside it reads past the table's end in C
TABLE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+[];:'\\\"<>?,./ "
SHIFT = (1, 64, 4096, 262144, 16777216)
JAVA = """import java.security.SecureRandom; import java.util.*;
public class R { public static void main(String[] a) throws Exception { Scanner s = new Scanner(System.in);
  while (s.hasNext()) { String t = s.next(), v = s.next(); SecureRandom r = SecureRandom.getInstance("SHA1PRNG");
    if (t.equals("L")) r.setSeed(Long.parseLong(v)); else r.setSeed(HexFormat.of().parseHex(v));
    StringBuilder b = new StringBuilder(); for (int i = 0; i < %d; i++) b.append(r.nextInt(29)).append(' ');
    System.out.println(b.toString().trim()); } } }
"""


def phrtsd(phrase: str) -> tuple[int, int] | None:
    """Return randlib's original phrtsd seeds, or None for a phrase with a character outside its table."""
    s1, s2 = 1234567890, 123456789
    p = phrase.rstrip(" ")
    if any(ch not in TABLE for ch in p):
        return None
    for ch in p:
        ix = TABLE.index(ch) + 1
        if ix == len(TABLE):
            ix = 0
        ichr = ix % 64 or 63
        values = [ichr - j + (63 if ichr - j < 1 else 0) for j in range(1, 6)]
        for j in range(5):
            s1 = (s1 + SHIFT[j] * values[j]) % TWOP30
            s2 = (s2 + SHIFT[j] * values[4 - j]) % TWOP30
    return s1, s2


def ignlgi(state: list[int]) -> int:
    """Advance randlib's two-stream generator in place and return its next 32-bit value."""
    s1, s2 = state
    k = s1 // 53668
    s1 = A1 * (s1 - k * 53668) - k * 12211
    s1 += M1 if s1 < 0 else 0
    k = s2 // 52774
    s2 = A2 * (s2 - k * 52774) - k * 3791
    s2 += M2 if s2 < 0 else 0
    state[:] = [s1, s2]
    z = s1 - s2
    return z + (M1 - 1) if z < 1 else z


def ignuin(state: list[int], *, hi: int) -> int:
    """Return a uniform integer in 0..hi from randlib by rejection."""
    ranp1 = hi + 1
    maxnow = 2147483561 // ranp1 * ranp1
    while (ign := ignlgi(state) - 1) > maxnow:
        pass
    return ign % ranp1


def randlib(phrase: str, *, n: int) -> list[int] | None:
    """Return n randlib integers in 0..28 for a phrase, or None if it is outside phrtsd's table."""
    seeds = phrtsd(phrase)
    if seeds is None:
        return None
    state = list(seeds)
    return [ignuin(state, hi=28) for _ in range(n)]


def randlib_check() -> bool:
    """Check the randlib port against the library's documented outputs."""
    state = list(phrtsd("En arkhe en ho Logos") or (0, 0))
    uni = [round(1.5 * ignlgi(state) * 4.65661305739177e-10, 5) for _ in range(3)]
    ints = [1 + ignuin(state, hi=999998) for _ in range(3)]
    return uni == [0.02021, 0.72981, 0.28370] and ints == [877502, 385465, 712626]


def sha1prng(items: list[tuple[str, str]]) -> list[list[int]]:
    """Return the SHA1PRNG key rows for the seeds by running Java."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "R.java").write_text(JAVA.replace("%d", str(LENGTH)))
        res = subprocess.run(
            ["java", str(Path(d) / "R.java")],
            input="\n".join(f"{t} {v}" for t, v in items),
            capture_output=True,
            text=True,
            check=True,
        )
    return [list(map(int, ln.split())) for ln in res.stdout.splitlines()]


def keys() -> tuple[list[str], np.ndarray, int]:
    """Return the names, key array and skipped count for randlib and SHA1PRNG over all seeds."""
    rn, rk, jn, items, skipped = [], [], [], [], 0
    for seed in [*d2.seeds(), *INTS]:
        label = str(seed)[:40]
        k = randlib(phrase=text(seed=seed) if isinstance(seed, bytes) else str(seed), n=LENGTH)
        if k is None:
            skipped += 1
        else:
            rn.append(f"{label} randlib")
            rk.append(k)
        items.append(("H", seed.hex()) if isinstance(seed, bytes) else ("L", str(signed(x=seed, bits=64))))
        jn.append(f"{label} SHA1PRNG")
    return rn + jn, np.array(rk + sha1prng(items=items), dtype=np.int64), skipped


def search(c: list[int], names: list[str], ks: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Decrypt with every key at both signs and return the best score and description."""
    out = (-99.0, "")
    for j, k in enumerate(ks):
        for sign in (1, -1):
            sc, p = decrypt(c, k=k, off=0, sign=sign, model=model)
            if sc > out[0]:
                out = (sc, f"{names[j]} sign {sign:+d} :: {lp.latin(p[:30])}")
    return out


def _work(item: tuple[int, list[int], list[int], list[str], np.ndarray]) -> tuple:
    i, c, cn, names, ks = item
    r, n = search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)
    return (r[0], n[0], "randlib and SHA1PRNG seeds", i, r[1])


def main() -> None:
    """Check randlib, run ten planted controls, then search the heads and copies."""
    names, ks, skipped = keys()
    print(
        f"python {sys.version.split()[0]}; keys {len(names)}; randlib phrases outside phrtsd's table {skipped}; "
        f"randlib check {randlib_check()}; SHA1PRNG rows {sum(n.endswith('SHA1PRNG') for n in names)}",
        flush=True,
    )
    rng = np.random.default_rng(589)
    ctrls = []
    for gen in ("randlib", "SHA1PRNG"):
        pool = [j for j, n in enumerate(names) if n.endswith(gen)]
        for j in rng.choice(pool, size=5, replace=False):
            plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=ks[int(j)], off=0)
            ctrls.append(search(c=plant, names=names, ks=ks, model=HELD)[0])
    print(f"   controls {[round(c, 3) for c in ctrls]}; found {sum(c >= d2.HIT for c in ctrls)} of 10", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_work, [(i, list(c), list(cn), names, ks) for i, c, cn in d2.CIPHERS]))
    k1.report(label=f"#589 randlib and SHA1PRNG seeded keys, skip rule ({len(rows)} heads)", rows=rows, ctrl=max(ctrls))


if __name__ == "__main__":
    main()
