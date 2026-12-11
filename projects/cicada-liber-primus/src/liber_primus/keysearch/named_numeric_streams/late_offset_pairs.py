"""Roadmap #089: #080.2's named-stream search at start offsets 4,096 to 13,999, and at offsets below 4,096 on the sum
and difference of each pair of named streams at the same index. Shared rule, trials clause per part, two controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.late_offset_pairs
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import combinations

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.named_numeric_streams import plain_numeric_streams as r80
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

LATE = (4_096, 14_000)
EARLY = (0, 4_096)


@cache
def _model() -> lp.NGram:
    return lp.NGram([[r for w in ws for r in w] for ws in lp.plain_segments()])


@cache
def streams() -> dict[str, np.ndarray]:
    """Return the named numeric streams as mod-29 arrays."""
    return {name: np.array(seq, dtype=np.int64) % lp.N for name, seq in keydiff.families().items()}


@cache
def pairs() -> dict[str, np.ndarray]:
    """Return the sum and difference mod 29 of every pair of named streams."""
    ks = streams()
    out = {}
    for a, b in combinations(ks, 2):
        out[f"{a} + {b}"] = (ks[a] + ks[b]) % lp.N
        out[f"{a} - {b}"] = (ks[a] - ks[b]) % lp.N
    return out


def search(c: list[int], k: np.ndarray, span: tuple[int, int], model: lp.NGram) -> tuple[float, str]:
    """Return the best interrupter-beam score over the prefilter's top offsets in span and every form."""
    win = np.lib.stride_tricks.sliding_window_view(k, r80.PRE)[span[0] : span[1]]
    best = (-99.0, "")
    for form, (sign, ks) in r80.FORMS.items():
        pre = model.score_batch((sign * np.array(c[: r80.PRE])[None, :] - ks * win) % lp.N)
        for off in np.argsort(-pre)[: r80.TOP] + span[0]:
            key = [int(x) for x in (ks * k[off:]) % lp.N]
            p, _ = lp.beam_decrypt(cipher=c, sign=sign, shift=0, key=key, model=model, width=r80.WIDTH)
            sc = model.score(p)
            if sc > best[0]:
                best = (sc, f"{form} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple[str, str, int, list[int], list[int]]) -> tuple[float, float, str, str, str, int]:
    part, name, i, c, cn = item
    k, span = (streams()[name], LATE) if part == "late" else (pairs()[name], EARLY)
    real, null = search(c=c, k=k, span=span, model=_model()), search(c=cn, k=k, span=span, model=_model())
    return real[0], null[0], real[1], part, name, i


def control(label: str, k: np.ndarray, off: int, span: tuple[int, int], plain: list[list[int]]) -> None:
    """Plant segment 4 under a key at an offset and print its score against the hit line."""
    model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    out, j = [], off
    for p in plain[3][: r80.HEAD]:
        if p == lp.F:
            out.append(p)
            continue
        out.append(int((p + k[j]) % lp.N))
        j += 1
    sc, desc = search(c=out, k=k, span=span, model=model)
    print(f"control {label}, offset {off}: {sc:.3f} ({desc[:40]}); hit {sc >= r80.HIT}", flush=True)


def report(label: str, *, rows: list[tuple]) -> None:
    """Print the real and null maxima, hit counts, trials clause and the top four searches."""
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"#089 {label}: searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= r80.HIT).sum())}, null hits {int((null >= r80.HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:4]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[4]} | segment {r[5]} {r[2]}")


def main() -> None:
    """Run both controls, then search the late-offset and pair streams on every head and report."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    print(f"python {sys.version.split()[0]}; streams {len(streams())}; pairs {len(pairs())}; late {LATE}")
    control(label="phi(primes)", k=streams()["phi(primes)"], off=9_000, span=LATE, plain=plain)
    control(label="primes + Fibonacci", k=pairs()["primes + Fibonacci"], off=1_234, span=EARLY, plain=plain)
    items = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][: r80.HEAD]
        if len(c) == r80.HEAD:
            cn = [int(x) for x in dshuffle(c=np.array(c), rng=rng)]
            items += [("late", name, i, c, cn) for name in streams()]
            items += [("pairs", name, i, c, cn) for name in pairs()]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, items))
    report(label="late offsets", rows=[r for r in rows if r[3] == "late"])
    report(label="stream pairs", rows=[r for r in rows if r[3] == "pairs"])


if __name__ == "__main__":
    main()
