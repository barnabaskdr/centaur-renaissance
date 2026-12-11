"""Round #309: k_i = φ(S_i) or p_(S_i) mod 29, S_i the running sum of cipher prime values since a segment, page or line
start (before or through c_i), decrypted directly on the eight heads and their permuted copies, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.running_sum_totient_key
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

LIMIT = 400_000
PV = lp.primes(lp.N)
_SIEVE = np.ones(LIMIT, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 633):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
P = np.flatnonzero(_SIEVE)
PHI = np.arange(LIMIT)
for _q in P:
    PHI[_q::_q] -= PHI[_q::_q] // _q
FORMS = {"phi(S)": lambda s: int(PHI[s]) % lp.N, "p_S": lambda s: int(P[s]) % lp.N}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def layout(i: int) -> dict[str, list[int]]:
    """Return the segment, page and line unit index of every rune of a segment."""
    line = page = 0
    lines, pages = [], []
    for ch in TEXTS[i]:
        if ch == "/":
            line += 1
        elif ch == "%":
            line, page = line + 1, page + 1
        elif ch in lp.IDX:
            lines.append(line)
            pages.append(page)
    return {"segment": [0] * len(lines), "page": pages, "line": lines}


def keys(c: list[int], unit: list[int], form: str, through: bool) -> list[int]:
    """Return the key stream from the running cipher prime sum within each unit."""
    out, s = [], 0
    for j, x in enumerate(c):
        if j and unit[j] != unit[j - 1]:
            s = 0
        if through:
            s += PV[x]
        out.append(FORMS[form](s))
        if not through:
            s += PV[x]
    return out


def best(c: list[int], lay: dict[str, list[int]], model: lp.NGram) -> tuple[float, str]:
    """Return the best decrypt over key forms, sum conventions and unit resets."""
    out = (-99.0, "")
    for form in FORMS:
        for through in (False, True):
            for reset, unit in lay.items():
                k = np.array(keys(c=c, unit=unit[: len(c)], form=form, through=through))
                for sign in (1, -1):
                    p = (np.array(c) - sign * k) % lp.N
                    sc = float(model.score_batch(p[None, :])[0])
                    if sc > out[0]:
                        out = (
                            sc,
                            f"{form} through {through} reset {reset} sign {sign:+d} :: {lp.latin(p[:30].tolist())}",
                        )
    return out


def main() -> None:
    """Run the planted control and the running-sum search on the heads and copies."""
    p, c = PLAIN[3][: d2.HEAD], []
    for x in p:
        k = FORMS["phi(S)"](sum(PV[y] for y in c))
        c.append((x + k) % lp.N)
    ctrl = best(c=c, lay={"segment": [0] * len(c)}, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    rows = []
    for i, ci, cn in d2.CIPHERS:
        lay = layout(i=i)
        r, n = best(c=list(ci), lay=lay, model=d2.MODEL), best(c=list(cn), lay=lay, model=d2.MODEL)
        rows.append((r[0], n[0], "running-sum feedback", i, r[1]))
    k1.report(label=f"#309 phi or prime of the running cipher total ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
