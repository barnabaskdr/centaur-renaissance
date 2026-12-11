"""Round #571: the 2013 onion shell's `primes` output (primes to 3301, most between 71 and 1229 left out, per the
archived 2013.md) and the primes it left out, as phi(p), p mod 29 or decimal digits, repeated, forwards or reversed.
#006.4's prefilter and skip beam, both signs, on 200-rune heads. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.artefact_keys.onion_shell_primes
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
K = e4.SPAN + 3 * d2.HEAD
SOURCE = lp.RAW / "cicada3301" / "2013.md"


def primes_to(n: int) -> list[int]:
    """Return the primes up to n by trial division."""
    return [p for p in range(2, n + 1) if all(p % q for q in range(2, int(p**0.5) + 1))]


def printed() -> tuple[list[int], list[int]]:
    """The shell's list from the tab-indented line after `primes`, and the archive's own missing-primes table."""
    text = SOURCE.read_text()
    block = text.split("### primes", 1)[1]
    line = next(ln for ln in block.splitlines() if ln.startswith("\t2 3 5 7"))
    table = block.split("Missing primes:", 1)[1].split("Missing primes in hex:", 1)[0]
    return [int(x) for x in line.split()], [int(x) for x in re.findall(r"\d+", table)]


def lists() -> dict[str, list[int]]:
    """Return the printed and the missing primes, checking the printed list against the archive."""
    shown, table = printed()
    every = primes_to(3301)
    if not set(shown) <= set(every):
        raise ValueError("the printed list holds a non-prime")
    missing = [p for p in every if p not in set(shown)]
    if missing != table:
        raise ValueError("the missing primes differ from the archive's table")
    return {"printed": shown, "missing": missing}


def streams() -> dict[str, np.ndarray]:
    """Return the phi(p), p mod 29 and digit streams of each prime list, forwards and reversed."""
    out = {}
    for name, ps in lists().items():
        vals = {
            "phi(p)": [(p - 1) % N for p in ps],
            "p": [p % N for p in ps],
            "digits": [int(d) for p in ps for d in str(p)],
        }
        for v, k in vals.items():
            for way, seq in (("forwards", k), ("reversed", k[::-1])):
                out[f"{name} primes, {v}, {way}"] = np.resize(np.array(seq, dtype=np.int64), K)
    return out


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Search every head and its null with one stream and return the best scores."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def main() -> None:
    """Check the printed list, run the control and, at the real stage, the search."""
    stage = os.environ["STAGE"]
    ls = lists()
    print(f"printed {len(ls['printed'])} primes, missing {len(ls['missing'])}; table matches the archive", flush=True)
    ks = streams()
    print(f"streams {len(ks)}; length {K}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (("printed primes, phi(p), forwards", 40), ("missing primes, digits, reversed", 200)):
        k = ks[name]
        ct = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off)
        sc, desc = e4.search(ct, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("571")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
