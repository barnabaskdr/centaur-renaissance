"""Roadmap #080.2: the named numeric streams as plain additive keys with no skip rule, as the plaintext-rewording
reading of the doublet deficit allows. Every start offset below 4,096 and three forms are prefiltered on 30 runes;
the top offsets go to page 56's interrupter beam on each unsolved head. Shared rule, trials clause, control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.plain_numeric_streams
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys import key_difference as keydiff
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

HEAD = 200
PRE = 30
TOP = 8
OFFSETS = 4_096
WIDTH = 16
HIT = -4.50
# plaintext = sign * c - key, so c = p + k, c = p - k and c = k - p
FORMS = {"c = p + k": (1, 1), "c = p - k": (1, -1), "c = k - p": (-1, -1)}


def search(c: list[int], k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Return the best interrupter-beam score over the prefilter's top offsets and every form."""
    win = np.lib.stride_tricks.sliding_window_view(k, PRE)[:OFFSETS]
    best = (-99.0, "")
    for form, (sign, ks) in FORMS.items():
        pre = model.score_batch((sign * np.array(c[:PRE])[None, :] - ks * win) % lp.N)
        for off in np.argsort(-pre)[:TOP]:
            key = [int(x) for x in (ks * k[off:]) % lp.N]
            p, _ = lp.beam_decrypt(cipher=c, sign=sign, shift=0, key=key, model=model, width=WIDTH)
            sc = model.score(p)
            if sc > best[0]:
                best = (sc, f"{form} offset {int(off)} :: {lp.latin(p[:30])}")
    return best


def control(k: np.ndarray, plain: list[list[int]]) -> None:
    """Plant segment 4 under the phi(primes) key at offset 1234 with interrupters and print its score."""
    model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    out, j = [], 1234
    for p in plain[3][:HEAD]:
        if p == lp.F:
            out.append(p)
            continue
        out.append(int((p + k[j]) % lp.N))
        j += 1
    sc, desc = search(c=out, k=k, model=model)
    print(f"control: segment 4, phi(primes), offset 1234, interrupters → {sc:.3f} ({desc[:30]}); hit {sc >= HIT}")


def main() -> None:
    """Search every named stream on every head beside its permuted copy and report."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    model = lp.NGram(plain)
    ks = {name: np.array(seq, dtype=np.int64) % lp.N for name, seq in keydiff.families().items()}
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; offsets {OFFSETS}; forms {len(FORMS)}; top {TOP}")
    control(k=ks["phi(primes)"], plain=plain)
    rows = []
    for i in lp.UNSOLVED:
        c = [r for w in segs[i][0] for r in w][:HEAD]
        if len(c) < HEAD:
            continue
        cn = dshuffle(c=np.array(c), rng=rng)
        for name, k in ks.items():
            real, desc = search(c=c, k=k, model=model)
            null, _ = search(c=cn, k=k, model=model)
            rows.append((real, null, name, i, desc))
        print(f"   segment {i} done", flush=True)
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(
        f"searches {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; "
        f"real hits {int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; "
        f"trials clause (real max > null max): {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:6]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
