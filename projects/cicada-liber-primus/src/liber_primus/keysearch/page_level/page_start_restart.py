"""Round #266: the φ(prime) stream restarted at each unsolved page's head, a 30-rune prefilter at offsets 0 to 15,000
and the skip beam on the 52 page heads beside difference-permuted copies, with a planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.page_start_restart
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

PRE, TOP, OFFSETS, MIN = 30, 8, 15_000, 100
K = np.array([(p - 1) % lp.N for p in lp.primes(15_600)], dtype=np.int64)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def pages() -> list[list[int]]:
    """Return the head of each unsolved page that has at least MIN runes."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for si, seg in enumerate(body.split("$")[:-1]):
        if si in lp.UNSOLVED:
            for pg in seg.split("%"):
                runes = [lp.IDX[c] for c in pg if c in lp.IDX]
                if len(runes) >= MIN:
                    out.append(runes[: d2.HEAD])
    return out


def search(c: list[int], model: lp.NGram) -> tuple[float, str]:
    """Prefilter the φ(prime) stream at both signs and offsets, then decrypt the best offsets."""
    best = (-99.0, "")
    win = np.lib.stride_tricks.sliding_window_view(K[: OFFSETS + PRE], PRE)
    for sign in (1, -1):
        pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            sc, p = decrypt(c, k=K, off=int(off), sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    real, desc = search(c=c, model=d2.MODEL)
    null, _ = search(c=cn, model=d2.MODEL)
    return real, null, "phi(primes)", i, desc


def main() -> None:
    """Plant a control, then search every page head beside its permuted copy and report."""
    rng = np.random.default_rng(266)
    pg = pages()
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=K, off=7_000), model=HELD)[0]
    print(f"python {sys.version.split()[0]}; pages {len(pg)}; control {ctrl:.3f}", flush=True)
    jobs = [(i, c, dshuffle(np.array(c), rng=rng)) for i, c in enumerate(pg)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs))
    k1.report(label=f"#266 phi(primes) at page starts, skip rule ({len(jobs)} pages)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
