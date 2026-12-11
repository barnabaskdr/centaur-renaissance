"""Roadmap #152, step 1: the full skip pipeline on one median-length held stream's 21 layered copies, timed and
projected by runes to the whole `layer` family (whole_segment_search.py, circumference_divinity_layer.py).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.layer_pipeline_timing
"""

import os
import sys
import time

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import circumference_divinity_layer as r152
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    b = r152.bases()
    name = sorted(b, key=lambda n: len(b[n]))[len(b) // 2]
    os.environ["LAYER_STREAM"] = name
    total = sum(map(len, b.values()))
    print(f"python {sys.version.split()[0]}; bases {len(b)}, runes {total:,}; timing {name} ({len(b[name]):,})")
    t0 = time.time()
    ws.main(
        run=ws.Run(
            model="pooled",
            texts="layer",
            forms=tuple(r91.FORMS),
            negate=False,
            label="layer timing",
            gpu=True,
            skip=True,
            windows=2,
        )
    )
    dt = time.time() - t0
    print(f"timing: {dt:.0f} s for {len(b[name]):,} runes; projected full run {dt * total / len(b[name]) / 60:.0f} min")
