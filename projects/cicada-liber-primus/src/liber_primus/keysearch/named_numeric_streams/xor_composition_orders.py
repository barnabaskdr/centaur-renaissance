"""Roadmap #084: over the nine named numeric streams at offsets below 4,096, XOR on the 5-bit index with overflow skips
(a beam over 0-2 skipped key values per rune), and within-word rune orders (reversal, rotation by one) before or
after an additive key. Shared rule plus trials clause; two controls without segment 4 in the model.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.xor_composition_orders
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

HEAD = 200
OFFSETS = 4_096
WIDTH = 16
XPRE, XTOP = 40, 8
OPRE, OTOP = 60, 16
HIT = -4.50
FORMS = {"c = p + k": (1, 1), "c = p - k": (1, -1), "c = k - p": (-1, -1)}
ORDERS = ("reversed", "rotated left", "rotated right")


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the nine named numeric streams as mod-29 arrays."""
    return {name: np.array(seq, dtype=np.int64) % lp.N for name, seq in keydiff.families().items()}


def xor_beam(c: list[int], *, k: np.ndarray, off: int, model: lp.NGram) -> tuple[float, list[int]]:
    """Return the beam's mean trigram score and plaintext under overflow-skip XOR from key offset `off`."""
    beams = [(0.0, off, ())]
    for ci in c:
        nxt = []
        for sc, j, p in beams:
            for m in range(3):
                if j + m >= len(k):
                    break
                r = ci ^ int(k[j + m])
                if r >= lp.N or any(r ^ int(k[j + t]) < lp.N for t in range(m)):
                    continue
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j + m + 1, (*p, r)))
        if not nxt:
            return -99.0, []
        beams = sorted(nxt, key=lambda b: -b[0])[:WIDTH]
    sc, _, p = beams[0]
    return sc / len(c), list(p)


def xor_search(c: list[int], *, k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Prefilter the XOR beam over the offsets on the head's first runes, then rescore the best."""
    pre = np.array([xor_beam(c=c[:XPRE], k=k, off=o, model=model)[0] for o in range(OFFSETS)])
    best = (-99.0, "")
    for off in np.argsort(-pre)[:XTOP]:
        sc, p = xor_beam(c=c, k=k, off=int(off), model=model)
        if sc > best[0]:
            best = (sc, f"xor offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def order_index(lens: list[int], *, order: str) -> np.ndarray:
    """Return fwd with ciphertext position i holding plaintext position fwd[i]."""
    out, s = [], 0
    for n in lens:
        step = {"reversed": None, "rotated left": 1, "rotated right": -1}[order]
        out += [s + n - 1 - t if step is None else s + (t + step) % n for t in range(n)]
        s += n
    return np.array(out)


def order_decrypt(c: np.ndarray, *, kw: np.ndarray, inv: np.ndarray, form: str, keyed: str) -> np.ndarray:
    """Decrypt all key windows under one rune-order inverse, form and keyed-order choice."""
    sign, ks = FORMS[form]
    n = len(c)
    if keyed == "cipher order":
        return ((sign * c[None, :] - ks * kw[:, :n]) % lp.N)[:, inv]
    return (sign * c[inv][None, :] - ks * kw[:, :n]) % lp.N


def order_search(ws: list[list[int]], *, k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Score every within-word order, form and keying over the offsets and return the best."""
    c = np.array([r for w in ws for r in w])
    kw = np.lib.stride_tricks.sliding_window_view(k, len(c))[:OFFSETS]
    cands = []
    for order in ORDERS:
        inv = np.argsort(order_index(lens=[len(w) for w in ws], order=order))
        for form in FORMS:
            for keyed in ("plain order", "cipher order"):
                p = order_decrypt(c=c, kw=kw, inv=inv, form=form, keyed=keyed)
                sc = model.score_batch(p[:, :OPRE])
                cands += [(float(sc[o]), order, form, keyed, int(o), p[o]) for o in np.argsort(-sc)[:OTOP]]
    best = (-99.0, "")
    for _, order, form, keyed, off, p in sorted(cands, key=lambda x: -x[0])[:OTOP]:
        sc = model.score(p)
        if sc > best[0]:
            best = (sc, f"{order}, {form}, key in {keyed}, offset {off} :: {lp.latin(list(p[:30]))}")
    return best


def head_words(ws: list[list[int]]) -> list[list[int]]:
    """Return the leading words of a segment that fit within the head length."""
    out, n = [], 0
    for w in ws:
        if n + len(w) > HEAD:
            break
        out.append(w)
        n += len(w)
    return out


def _null_words(ws: list[list[int]], *, rng) -> list[list[int]]:
    flat = dshuffle(c=np.array([r for w in ws for r in w]), rng=rng)
    out, s = [], 0
    for w in ws:
        out.append(flat[s : s + len(w)])
        s += len(w)
    return out


def _work(item: tuple[str, int, list[list[int]], list[list[int]]]) -> list[tuple]:
    name, i, ws, wn = item
    k, m = streams()[name], _model()
    c, cn = [r for w in ws for r in w], [r for w in wn for r in w]
    rows = [(*_pair(xor_search(c=c, k=k, model=m), null=xor_search(c=cn, k=k, model=m)), f"{name} :: xor", i)]
    real, null = order_search(ws=ws, k=k, model=m), order_search(ws=wn, k=k, model=m)
    return [*rows, (*_pair(real, null=null), f"{name} :: word order", i)]


def _pair(real: tuple[float, str], *, null: tuple[float, str]) -> tuple[float, float, str]:
    return real[0], null[0], real[1]


def controls() -> None:
    """Plant an XOR control and word-order controls and print their scores against the hit line."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    p, ks = plain[3][:HEAD], streams()
    k, j, out = ks["Fibonacci"], 500, []
    for r in p:
        while r ^ int(k[j]) >= lp.N:
            j += 1
        out.append(r ^ int(k[j]))
        j += 1
    sc, desc = xor_search(c=out, k=k, model=model)
    print(f"control xor: {sc:.3f} ({desc[:28]}); hit {sc >= HIT}")
    ws = head_words(ws=[w for w in lp.plain_segments()[3] if w])
    flat = np.array([r for w in ws for r in w])
    fwd = order_index(lens=[len(w) for w in ws], order="reversed")
    c = (flat[fwd] + ks["phi(primes)"][1234 + fwd]) % lp.N
    cw, s = [], 0
    for w in ws:
        cw.append([int(x) for x in c[s : s + len(w)]])
        s += len(w)
    sc, desc = order_search(ws=cw, k=ks["phi(primes)"], model=model)
    print(f"control word order: {sc:.3f} ({desc[:50]}); hit {sc >= HIT}", flush=True)


def main() -> None:
    """Search every named stream under XOR and word orders on every head and report."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    print(f"python {sys.version.split()[0]}; streams 9; offsets {OFFSETS}; beam {WIDTH}")
    controls()
    items = []
    for i in lp.UNSOLVED:
        if sum(map(len, segs[i][0])) < HEAD:
            continue
        ws = head_words(ws=[w for w in segs[i][0] if w])
        wn = _null_words(ws=ws, rng=rng)
        items += [(name, i, ws, wn) for name in streams()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, items) for r in rs]
    for fam in ("xor", "word order"):
        sub = [r for r in rows if r[3].endswith(fam)]
        real, null = np.array([r[0] for r in sub]), np.array([r[1] for r in sub])
        print(
            f"#084 {fam}: searches {len(sub)}; real max {real.max():.3f}, null max {null.max():.3f}; "
            f"real hits {int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; "
            f"trials clause (real max > null max): {real.max() > null.max()}"
        )
        for r in sorted(sub, reverse=True)[:4]:
            print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[3]} | segment {r[4]} {r[2]}")


if __name__ == "__main__":
    main()
