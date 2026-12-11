"""Roadmap #172: where #171's tied search loses its text controls. For each text control: whether the true offset and
phase are among window A's and B's candidates, at what rank, and the rescorer's score there against the score
returned.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.text_control_misses
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import tied_phase_layer as r154
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.shared_engines import gpu_word_scorer as gs
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

RUN = ws.Run(
    model="pooled",
    texts="forward",
    forms=tuple(r91.FORMS),
    negate=False,
    label="tied layer on the named streams",
    gpu=True,
    skip=True,
    windows=2,
    tied=True,
)


def _held(g: np.ndarray, *, phase: np.ndarray, off: int, true: int) -> int:
    ranks = np.argsort(np.argsort(-g, kind="stable"), kind="stable")
    ok = [ranks[j] for j in range(off, off + sk.SLACK + 1) if phase[j] == true]
    return int(min(ok)) if ok else -1


def main() -> None:
    """Report, for each text control, the rank of its true offset and phase in both windows."""
    _, _, plan = ws.setup(run=RUN)
    ws.use(model=RUN.model)
    items = [p for p in plan if p[2] == "text"]
    m = sk.CANDIDATES
    print(
        f"python {sys.version.split()[0]}; text controls {len(items)}; window A keeps {m}, each B pass {m // r154.PER}"
    )
    a, b = slice(0, r99.PRE), slice(r99.PRE, 2 * r99.PRE)
    for item in items:
        _, seed, _, seg, _, off, form, _, _ = item
        c, widx, k, _kname = ws.plant(item)
        layer = r154.LAYERS[seed // 2 % 2]
        cs = r154.copies(k=k, layer=layer)
        ks = [gs.key(k=x) for x in cs]
        n, true = len(k) - len(c), (-off) % len(layer)
        shift = r99.PRE - int((c[a] == lp.F).sum())
        g, phase = r154._merged(c=c[a], widx=widx[a], ks=ks, form=form, n=n, excl=seg, shift=0, back=0)
        rank_a = _held(g=g, phase=phase, off=off, true=true)
        passes = []
        for d in range(sk.SLACK + 1):
            gd, pd = np.full(n, -np.inf, dtype=np.float32), np.zeros(n, dtype=np.int64)
            for ph, kx in enumerate(ks):
                offs = np.arange((d - ph) % len(ks), n, len(ks))
                gd[offs], pd[offs] = gs.scores(c=c[b], widx=widx[b], k=kx, form=form, offs=offs + shift, excl=seg), ph
            passes.append(_held(g=gd, phase=pd, off=off, true=true))
        kept_b = [r for r in passes if 0 <= r < m // r154.PER]
        at = sk.programme_at(
            c=c, widx=widx, k=cs[true], form=form, offs=np.array([off]), excl=seg, slack=sk.SLACK, skips=True
        )
        print(
            f"   control {seed:2d} {layer:13s} {form:9s} offset {off} phase {true}: window A rank {rank_a}"
            f" (kept {0 <= rank_a < m}); window B pass ranks {passes} (kept {bool(kept_b)});"
            f" rescorer at the truth {float(at[0]):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
