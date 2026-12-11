"""Roadmap #016.7's fallback: its deletion controls reached the line 8 of 10 times, so the beam gains a branch that
drops a would-be doublet's rune with the key running on, and #008.1's families re-run through it under round #008's
rule. The beam ranks by trigram score plus a log prior on deletions and reports the score.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.deletion_branch_fallback
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import block_and_feedback_ciphers as u5
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N = lp.N
# A deletion happens where a would-be doublet (about 1 in 29) is dropped, at #016.7's rate of 0.81.
PRIOR_DEL = math.log(0.81 / 29)
PRIOR_KEEP = math.log(1 - 0.81 / 29)
# Width 4 recovered 8 of 10 deletion controls; width 16 recovered all 10, the worst at -4.12.
BEAM = 16


def decrypt_delete(c, k, off, sign, model):
    """Decrypt by beam with a skip branch and a deletion branch at would-be doublets."""
    beams = [(0.0, 0.0, off, ())]
    for i, ci in enumerate(c):
        nxt = []
        for rank, sc, j, p in beams:
            opts = [(((ci - sign * k[j % len(k)]) % N,), j + 1, PRIOR_KEEP)]
            if i and ci != c[i - 1]:
                q = (ci - sign * k[(j + 1) % len(k)]) % N
                if (q + sign * k[j % len(k)]) % N == c[i - 1]:
                    opts.append(((q,), j + 2, PRIOR_KEEP))
            if i:
                x = (c[i - 1] - sign * k[j % len(k)]) % N
                opts.append(((x, (ci - sign * k[(j + 1) % len(k)]) % N), j + 2, PRIOR_DEL))
            for rs, j2, prior in opts:
                q, inc = p, 0.0
                for r in rs:
                    inc += float(model.lt[q[-2], q[-1], r] if len(q) >= 2 else model.lu[r])
                    q = (*q, r)
                nxt.append((rank + inc + prior, sc + inc, j2, q))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    _, sc, _, p = beams[0]
    return sc / len(p), p


# Rebinding the name each search module imported; under spawn, workers re-run this module and rebind it too.
k1.decrypt = e4.decrypt = d2.decrypt = decrypt_delete  # ty: ignore[invalid-assignment]  — the rebinding above


def controls(rng: np.random.Generator) -> dict[str, list[float]]:
    """Plant segment 4 under deletion with 10 random keys and with each family's control key; return the scores."""
    segs = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    m = lp.NGram([s for n, s in enumerate(segs) if n != 3])
    p = segs[3][: k1.HEAD + 20]
    out = {"random keys": []}
    for _ in range(10):
        k = [int(x) for x in rng.integers(0, N, 97)]
        c = u5.delete_encipher(plain=p, k=k, off=0, rng=rng)[: k1.HEAD]
        out["random keys"].append(k1.cyclic_search(c=c, k=k, model=m)[0])
    k2 = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    kw = k1.keyword_lists()["ENERGY"]
    k5 = k1.number_lists()["KNOW THIS squares summed"]
    k6 = dict(d2.keys(b"LIBER PRIMUS IS THE WAY"))["sha256 chain reject"]

    def enc(k, off):
        return u5.delete_encipher(plain=p, k=[int(x) for x in k], off=off, rng=rng)[: k1.HEAD]

    out["K2"] = [e4.search(c=enc(k2, 4000), k=k2, model=m)[0]]
    out["K3"] = [k1.cyclic_search(c=enc(kw, 2), k=kw, model=m)[0]]
    out["K5"] = [k1.cyclic_search(c=enc(k5, 7), k=k5, model=m)[0]]
    out["K6"] = [d2.best_over(enc(k6, 5), k=k6, model=m)[0]]
    return out


def main() -> None:
    """Run the deletion controls, then re-run the #008.1 families through the deletion beam."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)} (200-rune heads); hit at ≥ {k1.HIT}")
    ctrl = controls(rng=rng)
    ok = sum(s >= k1.HIT for s in ctrl["random keys"])
    print(
        f"controls: random keys {np.round(ctrl['random keys'], 3)} ({ok}/10 reach the line); "
        f"{ {f: round(v[0], 3) for f, v in ctrl.items() if f != 'random keys'} }",
        flush=True,
    )
    ts = k1.text_streams()
    with ProcessPoolExecutor(max_workers=12) as pool:
        nl = k1.number_lists()
        rows = [r for rs in pool.map(k1._work_cyclic, nl.items()) for r in rs]
        k1.report(label="K5 numbers as repeating keys, deletion beam", rows=rows, ctrl=ctrl["K5"][0])
        kw = k1.keyword_lists()
        rows = [r for rs in pool.map(k1._work_cyclic, kw.items(), chunksize=64) for r in rs]
        k1.report(
            label=f"K3 words and lines as repeating keys ({len(kw)}), deletion beam", rows=rows, ctrl=ctrl["K3"][0]
        )
        rows = [r for rs in pool.map(k1._work_stream, ts.items(), chunksize=2) for r in rs]
        k1.report(label="K2 texts as keystreams, deletion beam", rows=rows, ctrl=ctrl["K2"][0])
        sd = k1.seeds()
        rows = [r for rs in pool.map(k1._work_seed, sd, chunksize=2) for r in rs]
        k1.report(label=f"K6 new seeds ({len(sd)}) through D2/E2/E2b/E3, deletion beam", rows=rows, ctrl=ctrl["K6"][0])


if __name__ == "__main__":
    main()
