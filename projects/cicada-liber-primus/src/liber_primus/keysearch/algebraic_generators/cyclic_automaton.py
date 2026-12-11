"""Round #279: a linear three-cell cyclic automaton over Z29 seeded by in-book primers and phrases as the key, every
rule, read row by row or down the centre, a 30-rune prefilter then the skip beam on the eight heads beside nulls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.cyclic_automaton
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP = 30, 8
SEEDS = [np.array(runes("".join(w.split())), dtype=np.int64) for w in (*k1.PRIMERS, *k1.PHRASES)]
_G = np.array(np.meshgrid(*[np.arange(lp.N)] * 3, indexing="ij")).reshape(3, -1)
RULES = _G[:, (_G[0] != 0) | (_G[2] != 0)]
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def stream(seed: np.ndarray, rules: np.ndarray, readout: str, length: int) -> np.ndarray:
    """Return the key streams of the automaton for every rule, read by rows or down the centre."""
    a, b, c = (x[:, None] for x in rules)
    s, out = np.broadcast_to(seed, (rules.shape[1], len(seed))), []
    gens = length if readout == "centre" else -(-length // len(seed))
    for _ in range(gens):
        s = (a * np.roll(s, 1, axis=1) + b * s + c * np.roll(s, -1, axis=1)) % lp.N
        out.append(s[:, len(seed) // 2 : len(seed) // 2 + 1] if readout == "centre" else s)
    return np.concatenate(out, axis=1)[:, :length]


def search(c: list[int], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Search every rule, readout and sign with the prefilter and the skip beam."""
    out = {}
    for readout in ("rows", "centre"):
        for sign in (1, -1):
            pre = np.concatenate(
                [
                    model.score_batch((np.array(c[:PRE])[None, :] - sign * stream(sd, RULES, readout, PRE)) % lp.N)
                    for sd in SEEDS
                ]
            )
            best = (-99.0, "")
            for j in np.argpartition(-pre, TOP)[:TOP]:
                si, ri = divmod(int(j), RULES.shape[1])
                kk = stream(SEEDS[si], RULES[:, ri : ri + 1], readout, len(c) + 400)[0]
                sc, p = decrypt(c, k=kk, off=0, sign=sign, model=model)
                if sc > best[0]:
                    best = (sc, f"seed {si} rule {tuple(RULES[:, ri].tolist())} :: {lp.latin(p[:30])}")
            out[f"{readout}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted control and the cyclic-automaton search on the heads and nulls."""
    k = stream(SEEDS[0], np.array([[3], [7], [11]]), "rows", d2.HEAD + 400)[0]
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), model=HELD)["rows, sign +1"][0]
    print(
        f"python {sys.version.split()[0]}; rules {RULES.shape[1]}; seeds {len(SEEDS)}; control {ctrl:.3f}", flush=True
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(label=f"#279 linear automaton keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
