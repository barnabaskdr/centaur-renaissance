"""Round #271: a key fed back from the plaintext's running Gematria sum (index or prime values), reset at each sentence
or clause from a start s, both signs, with and without the skip rule, on unsolved segments beside permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.running_gematria_sum_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM, dshuffle

RATE, START = 0.81, 7
MARKS = {"sentences": ".", "clauses": ".,;:"}
VALUES = {"index": list(range(lp.N)), "prime": [p % lp.N for p in lp.primes(lp.N)]}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def units(seg: str, marks: str) -> set[int]:
    """Return the rune positions where a sentence or clause starts."""
    starts, n, cut = {0}, 0, False
    for ch in seg.replace("/", ""):
        if ch in marks:
            cut = True
        elif ch in lp.IDX:
            if cut:
                starts.add(n)
            n, cut = n + 1, False
    return starts


def encipher(plain: list[int], *, starts: set[int], v: list[int], rng: np.random.Generator) -> list[int]:
    """Encipher with the running Gematria sum as key, reset at unit starts, with doublet insertion."""
    out, acc = [], 0
    for i, p in enumerate(plain):
        acc = START if i in starts else acc
        c = (p + acc) % lp.N
        if out and c == out[-1] and rng.random() < RATE:
            c = (p + acc + 1) % lp.N
        out.append(c)
        acc += v[p]
    return out


def decrypt(c: list[int], *, starts: set[int], v: list[int], s: int, sign: int, skip: bool, model: lp.NGram) -> tuple:
    """Decrypt by beam under a running-sum key reset at unit starts, with or without skips."""
    beams = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, acc, p in beams:
            acc = s if i in starts else acc
            opts = [(ci - sign * acc) % lp.N]
            if skip and i and ci != c[i - 1]:
                q = (ci - sign * (acc + 1)) % lp.N
                if (q + sign * acc) % lp.N == c[i - 1]:
                    opts.append(q)
            for r in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), acc + v[r], (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], starts: set[int], v: list[int], skip: bool, model: lp.NGram) -> tuple[float, str]:
    """Search every start value and sign for the best decrypt of a segment."""
    best = (-99.0, "")
    for sign in (1, -1):
        for s in range(lp.N):
            sc, p = decrypt(c=c, starts=starts, v=v, s=s, sign=sign, skip=skip, model=model)
            if sc > best[0]:
                best = (sc, f"s {s} sign {sign:+d} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple) -> tuple:
    i, c, cn, starts, name, v, skip = item
    real, desc = search(c=c, starts=starts, v=v, skip=skip, model=d2.MODEL)
    null, _ = search(c=cn, starts=starts, v=v, skip=skip, model=d2.MODEL)
    return real, null, name, i, desc


def main() -> None:
    """Run the sentence-start control, then the clause and sentence searches on the segments and copies."""
    rng = np.random.default_rng(271)
    texts = lp.IDDQD.read_text(encoding="utf-8")
    texts = texts[texts.index("\n\n", texts.index("Page")) :].split("$")[:-1]
    st4 = units(seg=texts[4], marks=MARKS["sentences"])
    ctrl_c = encipher(plain=PLAIN[3], starts=st4, v=VALUES["prime"], rng=rng)
    ctrl = search(c=ctrl_c, starts=st4, v=VALUES["prime"], skip=True, model=HELD)[0]
    n4 = sum(ch in lp.IDX for ch in texts[4])
    print(
        f"python {sys.version.split()[0]}; control runes {n4} = {len(PLAIN[3])}; units {len(st4)}; control {ctrl:.3f}"
    )
    segs, jobs = lp.segments(), []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w]
        if len(c) < d2.HEAD:
            continue
        cn = dshuffle(np.array(c), rng=rng)
        for form, marks in MARKS.items():
            starts = units(seg=texts[i], marks=marks)
            for vn, v in VALUES.items():
                for skip in (False, True):
                    jobs.append((i, c, cn, starts, f"{form}, {vn}, skip {skip}", v, skip))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs))
    k1.report(label=f"#271 running-sum feedback per unit ({len(jobs)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
