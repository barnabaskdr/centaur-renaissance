"""Roadmap #082: the families #080 reopened, over the nine named numeric streams at offsets below 4,096, no skips:
#006.1's compositions p_i = c_i -/+ k_i - g(x_(i-1)) for its 843 maps g and x = p or c, and multiplication in Z29. A
60-rune prefilter keeps the top 16 per stream, family and head. Shared rule; two controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.reopened_numeric_families
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.bounds.other_ciphers.primitive_compositions import G
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

HEAD = 200
PRE = 60
TOP = 16
OFFSETS = 4_096
CHUNK = 16
HIT = -4.50
GT = np.array(list(G.values()))
GN = list(G)
INV = np.array([0] + [pow(int(a), -1, lp.N) for a in range(1, lp.N)])


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


def streams() -> dict[str, np.ndarray]:
    """Return the nine named numeric streams as mod-29 arrays."""
    return {name: np.array(seq, dtype=np.int64) % lp.N for name, seq in keydiff.families().items()}


def compose(c: np.ndarray, kw: np.ndarray, gt: np.ndarray, x: str, sign: int) -> np.ndarray:
    """Return (maps, offsets, runes) decryptions of p_i = c_i - sign*k_i - g(x_(i-1)), with g(x_(-1)) = 0."""
    n = len(c)
    base = (c[None, :] - sign * kw[:, :n]) % lp.N
    if x == "c":
        gc = np.concatenate([np.zeros((len(gt), 1), dtype=np.int64), gt[:, c[:-1]]], axis=1)
        return (base[None, :, :] - gc[:, None, :]) % lp.N
    out = np.empty((len(gt), len(kw), n), dtype=np.int64)
    out[:, :, 0] = base[None, :, 0]
    rows = np.arange(len(gt))[:, None]
    for i in range(1, n):
        out[:, :, i] = (base[None, :, i] - gt[rows, out[:, :, i - 1]]) % lp.N
    return out


def multiply(c: np.ndarray, *, kw: np.ndarray, inverse: bool) -> np.ndarray:
    """Return the ciphertext times each key window, or its inverse, mod 29."""
    n = len(c)
    k = INV[kw[:, :n]] if inverse else kw[:, :n]
    return (c[None, :] * k) % lp.N


def _top(best: list, *, scores: np.ndarray, labels) -> list:
    flat = scores.ravel()
    idx = np.argpartition(-flat, min(TOP, len(flat) - 1))[:TOP]
    best += [(float(flat[j]), labels(np.unravel_index(j, scores.shape))) for j in idx]
    return sorted(best, reverse=True)[:TOP]


def search(c: list[int] | np.ndarray, k: np.ndarray, family: str, model: lp.NGram) -> tuple[float, str]:
    """Return the best whole-head score of one family under one stream, after the prefilter."""
    c, x = np.asarray(c), family[-1]
    k = k[k != 0] if family == "multiply" else k
    kw = np.lib.stride_tricks.sliding_window_view(k, HEAD)[:OFFSETS]
    best: list = []
    if family == "multiply":
        for inverse in (True, False):
            sc = model.score_batch(multiply(c=c[: PRE + 1], kw=kw, inverse=inverse)[:, 1:])
            best = _top(best, scores=sc[None, :], labels=lambda ix, v=inverse: ("multiply", v, int(ix[1])))
    else:
        for sign in (1, -1):
            for s in range(0, len(GT), CHUNK):
                d = compose(c=c[: PRE + 1], kw=kw, gt=GT[s : s + CHUNK], x=x, sign=sign)
                sc = model.score_batch(d[:, :, 1:].reshape(-1, PRE)).reshape(d.shape[:2])
                best = _top(best, scores=sc, labels=lambda ix, sg=sign, s0=s: (x, sg, s0 + int(ix[0]), int(ix[1])))
    out = (-99.0, "")
    for _, lab in best:
        if lab[0] == "multiply":
            p = multiply(c=c, kw=kw[lab[2] : lab[2] + 1], inverse=lab[1])[0]
            desc = f"multiply {'by inverse' if lab[1] else 'direct'} offset {lab[2]}"
        else:
            _, sg, gi, off = lab
            p = compose(c=c, kw=kw[off : off + 1], gt=GT[gi : gi + 1], x=x, sign=sg)[0, 0]
            desc = f"x = {x}, g {GN[gi]}, sign {sg:+d} offset {off}"
        sc = model.score(p[1:])
        if sc > out[0]:
            out = (sc, f"{desc} :: {lp.latin(list(p[:30]))}")
    return out


def _work(item: tuple[str, int, list[int], list[int]]) -> list[tuple]:
    name, i, c, cn = item
    k = streams()[name]
    rows = []
    for family in ("compose x=p", "compose x=c", "multiply"):
        real, desc = search(c=c, k=k, family=family, model=_model())
        null, _ = search(c=cn, k=k, family=family, model=_model())
        rows.append((real, null, f"{name} :: {family}", i, desc))
    return rows


def controls() -> None:
    """Plant a composition and a multiplication control and print their scores against the hit line."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    p, ks = np.array(plain[3][:HEAD]), streams()
    k = ks["phi(primes)"][1234 : 1234 + HEAD]
    prime = GT[GN.index("prime")]
    c = (p + k + np.concatenate([[0], prime[p[:-1]]])) % lp.N
    sc, desc = search(c=list(c), k=ks["phi(primes)"], family="compose x=p", model=model)
    print(f"control composition: {sc:.3f} ({desc[:44]}); hit {sc >= HIT}")
    k = ks["primes"][ks["primes"] != 0][77 : 77 + HEAD]
    c = (p * k) % lp.N
    sc, desc = search(c=list(c), k=ks["primes"], family="multiply", model=model)
    print(f"control multiplication: {sc:.3f} ({desc[:44]}); hit {sc >= HIT}", flush=True)


def main() -> None:
    """Search every named stream on every head under all families beside permuted copies and report."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    print(f"python {sys.version.split()[0]}; streams 9; maps {len(GT)}; offsets {OFFSETS}; prefilter {PRE}, top {TOP}")
    controls()
    items = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][:HEAD]
        if len(c) == HEAD:
            cn = dshuffle(c=np.array(c), rng=rng)
            items += [(name, i, c, cn) for name in streams()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items) for r in rs]
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"searches {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} | segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
