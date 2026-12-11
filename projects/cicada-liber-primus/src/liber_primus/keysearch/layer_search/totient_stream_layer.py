"""Roadmap #164: whether a held text's φ(prime) stream, its prime stream less one, scores as the prime stream under the
pooled skip rescorer and GPU prefilter, signs off and on, at random offsets on every unsolved segment; the prime
stream plus the rune stream's parity is the control that must differ.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.totient_stream_layer
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import circumference_divinity_layer as r152
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

OFFSETS = int(os.environ.get("OFFSETS", "500"))


def _scores(c: np.ndarray, *, widx: np.ndarray, k: np.ndarray, form: str, offs: np.ndarray, signs: bool) -> tuple:
    cpu = sk.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=-1, slack=sk.SLACK, skips=True, signs=signs)
    a = slice(0, r99.PRE)
    gpu = gs.scores(c=c[a], widx=widx[a], k=gs.key(k=k), form=form, offs=offs, excl=-1, signs=signs)
    return cpu, gpu


def main() -> None:
    """Compare phi(prime) and control scores against the prime stream and print the worst gaps."""
    ws.use(model="pooled")
    b = r152.bases()
    primes = sorted((n for n in b if n.endswith(" :: prime") and len(b[n]) > 20_000), key=lambda n: len(b[n]))
    texts = [primes[0], primes[len(primes) // 2], primes[-1]]
    print(f"python {sys.version.split()[0]}; texts {texts}; offsets {OFFSETS} per segment", flush=True)
    segs, rng = lp.segments(), np.random.default_rng(164)
    worst = {"phi cpu": 0.0, "phi gpu": 0.0, "control cpu": 0.0, "control gpu": 0.0}
    for name in texts:
        base = name.rsplit(" :: ", 1)[0]
        kp, kf, kr = (b[f"{base} :: {t}"].astype(np.int64) for t in ("prime", "phi(prime)", "rune"))
        if not np.all((kp - kf) % lp.N == 1):
            raise ValueError(f"{base}: φ(prime) is not prime less one")
        kc = (kp + kr % 2) % lp.N
        for i in lp.UNSOLVED:
            c, widx = (np.asarray(x) for x in r100.whole(words=segs[i][0]))
            offs = rng.integers(sk.SLACK, len(kp) - len(c), size=OFFSETS)
            for form in r91.FORMS:
                for signs in (False, True):
                    p, f, ctl = (_scores(c=c, widx=widx, k=k, form=form, offs=offs, signs=signs) for k in (kp, kf, kc))
                    worst["phi cpu"] = max(worst["phi cpu"], float(np.abs(p[0] - f[0]).max()))
                    worst["phi gpu"] = max(worst["phi gpu"], float(np.abs(p[1] - f[1]).max()))
                    worst["control cpu"] = max(worst["control cpu"], float(np.abs(p[0] - ctl[0]).max()))
                    worst["control gpu"] = max(worst["control gpu"], float(np.abs(p[1] - ctl[1]).max()))
        print(f"   {base}: worst so far { ({k: f'{v:.2e}' for k, v in worst.items()}) }", flush=True)
    same = worst["phi cpu"] <= 1e-9 and worst["phi gpu"] <= 1e-4
    print(f"identical: {same}; control differs: {worst['control cpu'] > 1e-3}")


if __name__ == "__main__":
    main()
