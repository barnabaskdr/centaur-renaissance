"""Roadmap #165: #155 rerun with #162's per-pass window B, the forward held streams but φ(prime) in FORWARD_PART i/n
slices through whole_segment_search.py's skip pipeline with the tied layer; the named streams keep #155's result.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.layer_window_rerun
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    ws.main(
        run=ws.Run(
            model="pooled",
            texts="forward",
            forms=tuple(r91.FORMS),
            negate=False,
            label=f"tied layer, per-pass window B, part {os.environ['FORWARD_PART']}",
            gpu=True,
            skip=True,
            windows=2,
            tied=True,
            named=False,
        )
    )
