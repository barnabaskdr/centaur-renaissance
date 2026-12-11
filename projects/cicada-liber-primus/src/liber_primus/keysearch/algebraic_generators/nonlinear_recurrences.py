"""Round #254: keys k_i = f(k_(i-2), k_(i-1)) mod 29 for five non-linear forms and every constant, each cycle of the
841-state graph once, through #008.2's stream search under the skip rule on the eight heads beside permuted copies,
with two planted controls; RECURRENCE_PART i/n splits by map.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.nonlinear_recurrences
"""

import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N, TAIL = lp.N, 400
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
FORMS: dict[str, Callable[[int, int, int], int]] = {
    "ab + c": lambda a, b, c: a * b + c,
    "b^2 + a + c": lambda a, b, c: b * b + a + c,
    "a^2 + b + c": lambda a, b, c: a * a + b + c,
    "(a + b)^2 + c": lambda a, b, c: (a + b) ** 2 + c,
    "b^3 + a + c": lambda a, b, c: b**3 + a + c,
}


def cycles(form: str, *, c: int) -> list[list[int]]:
    """Return each cycle of the map (a, b) -> (b, f(a, b, c)) as its key runes, one per state on the cycle."""
    f = FORMS[form]
    nxt = {(a, b): (b, f(a, b, c) % N) for a in range(N) for b in range(N)}
    seen, out = set(), []
    for s in nxt:
        path, s0 = {}, s
        while s0 not in seen and s0 not in path:
            path[s0] = len(path)
            s0 = nxt[s0]
        if s0 in path:
            order = list(path)[path[s0] :]
            out.append([b for _, b in order])
        seen.update(path)
    return out


def stream(cyc: list[int]) -> np.ndarray:
    """Return a cycle repeated to its length plus a tail as a key stream."""
    reps = -(-(len(cyc) + TAIL) // len(cyc))
    return np.array((cyc * reps)[: len(cyc) + TAIL], dtype=np.int64)


def keys() -> dict[str, np.ndarray]:
    """Return the key stream of every cycle for every form and constant."""
    out = {}
    for form in FORMS:
        for c in range(N):
            for j, cyc in enumerate(cycles(form=form, c=c)):
                out[f"{form}, c {c}, cycle {j} (period {len(cyc)})"] = stream(cyc=cyc)
    return out


def _work(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Run the planted controls and the non-linear recurrence search on the heads and copies."""
    ks = keys()
    ctrls = []
    for form, c, off in (("b^2 + a + c", 1, 17), ("ab + c", 3, 5)):
        k = stream(cyc=max(cycles(form=form, c=c), key=len))
        ctrls.append(e4.search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=off), k=k, model=HELD)[0])
    periods = sorted(len(k) - TAIL for k in ks.values())
    print(
        f"python {sys.version.split()[0]}; keys {len(ks)}; periods {periods[0]}-{periods[-1]}; controls "
        f"{[round(x, 3) for x in ctrls]}",
        flush=True,
    )
    i, n = map(int, os.environ.get("RECURRENCE_PART", "0/1").split("/"))
    part = {name: ks[name] for name in sorted(ks)[i::n]}
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, part.items(), chunksize=8) for r in rs]
    k1.report(
        label=f"#254 two-rune recurrences, skip rule, part {i}/{n} ({len(part)} keys)",
        rows=rows,
        ctrl=min(ctrls) if all(x >= k1.HIT for x in ctrls) else -99.0,
    )


if __name__ == "__main__":
    main()
