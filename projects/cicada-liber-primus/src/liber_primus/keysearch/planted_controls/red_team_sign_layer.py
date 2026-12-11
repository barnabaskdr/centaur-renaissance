"""Roadmap #150: #139's red-team test for the two operations #141 found uncovered, a per-word sign set by the word's
own numbers and a CIRCUMFERENCE or DIVINITY layer in key-index space, searched blind by #135's skip search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.red_team_sign_layer
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.planted_controls import red_team_blind_test as r139
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

MECHANISMS = ("baseline", "sign by index", "sign by prime", "sign by sum", "FIRFUMFERENFE", "DIVINITY")
TRANSFORMS = ("rune", "prime", "phi(prime)")


def plan(seed: int) -> list[tuple]:
    """Return EACH controls per mechanism: (index, mechanism, segment, text, transform, offset, form, shift, phase)."""
    rng = np.random.default_rng(seed)
    held = {**r77.tiers()[0], **r77.tiers()[1]}
    texts = sorted(
        t for t in set(held) & set(r77.raw()) if min(map(len, r139._streams(text=t, transform="rune"))) > r139.ROOM
    )
    named = list(r95.streams())
    out = []
    for i in range(r139.EACH * len(MECHANISMS)):
        mech = MECHANISMS[i % len(MECHANISMS)]
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        text = texts[rng.integers(len(texts))]
        transform = TRANSFORMS[rng.integers(len(TRANSFORMS))]
        form = tuple(r91.FORMS)[rng.integers(len(r91.FORMS))]
        shift = (named[rng.integers(len(named))], int(rng.integers(1_000)))
        out.append((i, mech, seg, text, transform, float(rng.random()), form, shift, int(rng.integers(13))))
    return out


def _signs(p: np.ndarray, *, widx: np.ndarray, mech: str) -> np.ndarray:
    first = {w: int(p[t]) for t, w in reversed(list(enumerate(widx)))}
    total = np.bincount(widx, weights=e1.PRIMES[p]).astype(np.int64)
    if mech == "sign by index":
        minus = {w: r % 2 == 1 for w, r in first.items()}
    elif mech == "sign by prime":
        minus = {w: e1.PRIMES[r] % 4 == 3 for w, r in first.items()}
    elif mech == "sign by sum":
        minus = {w: total[w] % 2 == 1 for w in first}
    else:
        minus = dict.fromkeys(first, False)
    return np.array([-1 if minus[w] else 1 for w in widx])


def plant(item: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a control's planted ciphertext, its word index and the held stream it was keyed from."""
    i, mech, seg, text, transform, where, form, (sname, soff), phase = item
    ws.use(model=r139.MODEL)
    held, _ = r139._streams(text=text, transform=transform)
    named = r95.streams()
    p, widx = r100.whole(words=ws.plaintexts(model=r139.MODEL)[seg])
    p, widx = np.asarray(p), np.asarray(widx)
    room = 3 * len(p)
    off = room + int(where * (len(held) - 2 * room))
    sign, kk = r91.FORMS[form]
    sgn = _signs(p=p, widx=widx, mech=mech)
    lay = e1.key_array(name=mech, n=len(mech)) if mech in MECHANISMS[4:] else np.zeros(1, dtype=np.int64)
    rng = np.random.default_rng((150, i))
    c, j = [], 0

    def key(j: int) -> int:
        return int(held[off + j] + lay[(phase + j) % len(lay)])

    for t, r in enumerate(p):
        if r == lp.F:
            c.append(lp.F)
            continue
        shift = int(named[sname][widx[t] + soff])
        x = int(sign * (r + kk * sgn[t] * key(j) + shift) % lp.N)
        while c and x == c[-1] and rng.random() < r139.Q:
            j += 1
            x = int(sign * (r + kk * sgn[t] * key(j) + shift) % lp.N)
        c.append(x)
        j += 1
    return np.array(c), widx, held


def _run(item: tuple) -> tuple[float, int]:
    c, widx, held = plant(item)
    seg = item[2]
    sc, _ = sk.search_skip(
        family="text", c=c, widx=widx, k=held.astype(np.int64), excl=seg, forms=tuple(r91.FORMS), scale=1, windows=2
    )
    return sc, int((c[1:] == c[:-1]).sum())


def main() -> None:
    """Search each planted mechanism blind and report which fall above #139's line."""
    items = plan(seed=150)
    print(f"python {sys.version.split()[0]}; controls {len(items)}; line {r139.LINE}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        res = list(pool.map(_run, items))
    for item, (sc, dbl) in zip(items, res, strict=True):
        i, mech, seg, text, transform, _, form, _, _ = item
        print(f"   {mech:13s} control {i}: segment {seg}, {text} :: {transform} {form} → {sc:.3f}; doublets {dbl}")
    for mech in MECHANISMS:
        found = sum(sc > r139.LINE for item, (sc, _) in zip(items, res, strict=True) if item[1] == mech)
        print(f"{mech}: {found} of {r139.EACH} above {r139.LINE}; covered: {found >= r139.COVERED}")


if __name__ == "__main__":
    main()
