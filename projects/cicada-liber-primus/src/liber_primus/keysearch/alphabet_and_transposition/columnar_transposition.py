"""Roadmap #087: columnar transposition of each unsolved segment's runes (separators kept), then a named numeric stream
as an additive key in cipher or plaintext order. Orders: 3301's 2014 14-column order and 7-column key, and natural
and reversed columns at widths 2-20, each forwards and inverted. Vectorised prefilter; shared rule; two controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.columnar_transposition
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

OFFSETS = 4_096
PRE, TOP, SCORE = 60, 16, 200
HIT = -4.50
FORMS = {"c = p + k": (1, 1), "c = p - k": (1, -1), "c = k - p": (-1, -1)}
ORDER_14 = (2, 8, 9, 1, 12, 13, 11, 4, 5, 7, 3, 0, 6, 10)  # read order of the columns
KEY_7 = (1, 7, 3, 6, 2, 5, 4)  # column ranks; the read order is their argsort


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the named numeric key streams reduced mod 29."""
    return {name: np.array(seq, dtype=np.int64) % lp.N for name, seq in keydiff.families().items()}


def columnar(n: int, *, order: tuple[int, ...]) -> np.ndarray:
    """Return fwd with ciphertext position i holding plaintext position fwd[i], rows of len(order) read by columns."""
    w = len(order)
    return np.array([r * w + col for col in order for r in range(-(-n // w)) if r * w + col < n])


def orders() -> dict[str, tuple[int, ...]]:
    """Return the named column orders: the 3301 orders and widths 2 to 20, natural and reversed."""
    out = {"3301 14-column order": ORDER_14, "3301 7-column key": tuple(int(x) for x in np.argsort(KEY_7))}
    for w in range(2, 21):
        out[f"width {w}"] = tuple(range(w))
        out[f"width {w} reversed"] = tuple(range(w))[::-1]
    return out


def transpositions(n: int) -> dict[str, np.ndarray]:
    """Return every forwards and inverted order's inverse index: plaintext j sits at ciphertext position inv[j]."""
    out = {}
    for name, order in orders().items():
        fwd = columnar(n=n, order=order)
        out[name] = np.argsort(fwd)
        out[f"{name}, inverted"] = fwd
    return out


def decrypt(c: np.ndarray, *, k: np.ndarray, inv: np.ndarray, offs: np.ndarray, form: str, keyed: str, m: int):
    """Return the first m plaintext runes for each offset in offs, as (offsets, m)."""
    sign, ks = FORMS[form]
    pos = inv[:m]
    kidx = offs[:, None] + (pos[None, :] if keyed == "cipher order" else np.arange(m)[None, :])
    return (sign * c[pos][None, :] - ks * k[kidx]) % lp.N


def search(c: np.ndarray, k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Search every transposition, form and keying order of a segment against a key stream."""
    offs = np.arange(min(OFFSETS, len(k) - len(c)))
    best = (-99.0, "")
    for tname, inv in transpositions(n=len(c)).items():
        for form in FORMS:
            for keyed in ("cipher order", "plain order"):
                sc = model.score_batch(decrypt(c=c, k=k, inv=inv, offs=offs, form=form, keyed=keyed, m=PRE))
                top = offs[np.argsort(-sc)[:TOP]]
                p = decrypt(c=c, k=k, inv=inv, offs=top, form=form, keyed=keyed, m=min(SCORE, len(c)))
                full = model.score_batch(p)
                j = int(np.argmax(full))
                if full[j] > best[0]:
                    best = (
                        float(full[j]),
                        f"{tname}, {form}, key in {keyed}, offset {top[j]} :: {lp.latin(list(p[j][:30]))}",
                    )
    return best


def _work(item: tuple[str, int, np.ndarray, np.ndarray]) -> tuple[float, float, str, str, int]:
    name, i, c, cn = item
    k, m = streams()[name], _model()
    real, null = search(c=c, k=k, model=m), search(c=cn, k=k, model=m)
    return real[0], null[0], real[1], name, i


def controls() -> None:
    """Plant two columnar-transposed controls and check the search recovers them."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    p, ks = np.array(plain[3]), streams()
    fwd = columnar(n=len(p), order=ORDER_14)
    c = (p[fwd] + ks["phi(primes)"][1234 : 1234 + len(p)]) % lp.N
    sc, desc = search(c=c, k=ks["phi(primes)"], model=model)
    print(f"control 14-column, cipher-order key: {sc:.3f} ({desc[:60]}); hit {sc >= HIT}")
    fwd = columnar(n=len(p), order=tuple(int(x) for x in np.argsort(KEY_7)))
    c = ((p + ks["primes"][77 : 77 + len(p)]) % lp.N)[fwd]
    sc, desc = search(c=c, k=ks["primes"], model=model)
    print(f"control 7-column, plain-order key: {sc:.3f} ({desc[:60]}); hit {sc >= HIT}", flush=True)


def main() -> None:
    """Run the controls, then the transposition search on the unsolved segments and nulls."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    print(f"python {sys.version.split()[0]}; orders {len(orders())} (x2 inverted); streams 9; offsets {OFFSETS}")
    controls()
    items = []
    for i in lp.UNSOLVED:
        c = np.array([r for w in segs[i][0] for r in w])
        if len(c) >= SCORE:
            cn = np.array(dshuffle(c=c, rng=rng))
            items += [(name, i, c, cn) for name in streams()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, items))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#087 searches {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[3]} | segment {r[4]} {r[2]}")


if __name__ == "__main__":
    main()
