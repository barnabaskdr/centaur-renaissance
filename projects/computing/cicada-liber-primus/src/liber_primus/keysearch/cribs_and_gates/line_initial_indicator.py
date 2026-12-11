"""Round #275: the first rune of each line read as an indicator that starts the φ(prime) stream or a primer for the
rest of the line, each line through the skip beam, scored per segment beside permuted copies, with a planted
control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.cribs_and_gates.line_initial_indicator
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

MIN = 5
PHI = np.array([(p - 1) % lp.N for p in lp.primes(16_000)], dtype=np.int64)
PV = lp.primes(lp.N)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def lines(seg: str) -> list[list[int]]:
    """Split a segment into lines of rune indices, keeping those of the minimum length."""
    out = [[lp.IDX[c] for c in ln if c in lp.IDX] for ln in re.split(r"[/%]", seg)]
    return [ln for ln in out if len(ln) >= MIN]


def starts(ind: list[int]) -> dict[str, tuple[np.ndarray, list[int]]]:
    """Return the key stream and start index per line for each indicator reading."""
    cum = np.cumsum([PV[r] for r in ind]).tolist()
    out = {
        "phi, at index": (PHI, ind),
        "phi, at prime value": (PHI, [PV[r] for r in ind]),
        "phi, at running indicator sum": (PHI, cum),
    }
    for w in k1.PRIMERS:
        k = np.array(runes(w), dtype=np.int64)
        out[f"primer {w}"] = (k, [r % len(k) for r in ind])
    return out


def search(ls: list[list[int]], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Return the best score and head decrypt per indicator form over all lines of a segment."""
    out = {}
    for name, (k, st) in starts(ind=[ln[0] for ln in ls]).items():
        best = (-99.0, "")
        for sign in (1, -1):
            tot, n, head = 0.0, 0, []
            for ln, s in zip(ls, st, strict=True):
                sc, p = decrypt(ln[1:], k=k, off=s, sign=sign, model=model)
                tot, n = tot + sc * (len(ln) - 1), n + len(ln) - 1
                head = head or list(p)
            if tot / n > best[0]:
                best = (tot / n, f"sign {sign:+d} :: {lp.latin(head[:30])}")
        out[name] = best
    return out


def _work(item: tuple[int, list[list[int]], list[list[int]]]) -> list[tuple]:
    i, ls, ln = item
    real, null = search(ls=ls, model=d2.MODEL), search(ls=ln, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted control, then the indicator search on each segment and its permuted copies."""
    rng = np.random.default_rng(275)
    plain, ctrl_ls = PLAIN[3], []
    for ln in lines(seg=TEXTS[9]):
        chunk, plain = plain[: len(ln) - 1], plain[len(ln) - 1 :]
        if len(chunk) < MIN - 1:
            break
        r = int(rng.integers(0, lp.N))
        ctrl_ls.append([r, *k1.encipher(plain=chunk, k=PHI, off=PV[r])])
    ctrl = search(ls=ctrl_ls, model=HELD)["phi, at prime value"][0]
    print(f"python {sys.version.split()[0]}; control lines {len(ctrl_ls)}; control {ctrl:.3f}", flush=True)
    jobs = []
    for i in lp.UNSOLVED:
        ls = lines(seg=TEXTS[i])
        flat = [r for ln in ls for r in ln]
        if len(flat) < d2.HEAD:
            continue
        sh, ln_null, a = dshuffle(np.array(flat), rng=rng), [], 0
        for ln in ls:
            ln_null.append(sh[a : a + len(ln)])
            a += len(ln)
        jobs.append((i, ls, ln_null))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, jobs) for r in rs]
    k1.report(label=f"#275 line-start indicators ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
