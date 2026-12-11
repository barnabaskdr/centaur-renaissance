"""Round #315: each sentence, clause, line or page keyed from a fixed stream (φ(p), p or a primer) at an offset set by
the previous unit's cipher or plaintext Gematria sum, decrypted directly on the eight heads and permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.unit_entry_point
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback.running_sum_totient_key import HELD, PLAIN, TEXTS
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

LENGTH = 30_000
PV = lp.primes(lp.N)
_SIEVE = np.ones(360_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 601):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
_P = np.flatnonzero(_SIEVE)[:LENGTH]
STREAMS = {"phi(p)": (_P - 1) % lp.N, "p": _P % lp.N} | {w: np.resize(np.array(runes(w)), LENGTH) for w in k1.PRIMERS}


def layout(i: int) -> dict[str, list[int]]:
    """Return the sentence, clause, line and page label of every rune of a segment."""
    ids, out = (
        {"sentence": 0, "clause": 0, "line": 0, "page": 0},
        {k: [] for k in ("sentence", "clause", "line", "page")},
    )
    for ch in TEXTS[i]:
        if ch == ".":
            ids["sentence"] += 1
            ids["clause"] += 1
        elif ch in ",;:":
            ids["clause"] += 1
        elif ch == "/":
            ids["line"] += 1
        elif ch == "%":
            ids["line"] += 1
            ids["page"] += 1
        elif ch in lp.IDX:
            for k in out:
                out[k].append(ids[k])
    return out


def decrypt(c: list[int], *, unit: list[int], k: np.ndarray, source: str, sign: int) -> np.ndarray:
    """Return the plaintext with each unit entered at the previous unit's Gematria sum."""
    p, start, prev, j0 = np.zeros(len(c), dtype=np.int64), 0, 0, 0
    for j, x in enumerate(c):
        if j and unit[j] != unit[j - 1]:
            src = c[j0:j] if source == "cipher" else p[j0:j]
            prev, j0 = sum(PV[int(r)] for r in src), j
            start = j
        p[j] = (x - sign * k[(prev + j - start) % LENGTH]) % lp.N
    return p


def best(c: list[int], lay: dict[str, list[int]], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and description over unit kinds, sources, streams and signs."""
    cands, names = [], []
    for kind, unit in lay.items():
        for source in ("cipher", "plain"):
            for name, k in STREAMS.items():
                for sign in (1, -1):
                    cands.append(decrypt(c=c, unit=unit[: len(c)], k=k, source=source, sign=sign))
                    names.append(f"{kind} {source} {name} sign {sign:+d}")
    sc = model.score_batch(np.array(cands))
    j = int(np.argmax(sc))
    return float(sc[j]), f"{names[j]} :: {lp.latin(cands[j][:30].tolist())}"


def main() -> None:
    """Plant a sentence-keyed control, then score every head and permuted copy."""
    lay4 = layout(i=lp.SOLVED_PLAIN[3])
    p, unit, c, prev, j0, start = PLAIN[3][: d2.HEAD], lay4["sentence"], [], 0, 0, 0
    for j, x in enumerate(p):
        if j and unit[j] != unit[j - 1]:
            prev, j0, start = sum(PV[r] for r in c[j0:j]), j, j
        c.append(int((x + STREAMS["phi(p)"][(prev + j - start) % LENGTH]) % lp.N))
    ctrl = best(c=c, lay={"sentence": unit}, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; variants {4 * 2 * len(STREAMS) * 2}; control {ctrl:.3f}", flush=True)
    rows = []
    for i, ci, cn in d2.CIPHERS:
        lay = layout(i=i)
        r, n = best(c=list(ci), lay=lay, model=d2.MODEL), best(c=list(cn), lay=lay, model=d2.MODEL)
        rows.append((r[0], n[0], "previous-unit entry", i, r[1]))
    k1.report(label=f"#315 previous unit's sum as entry point ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
