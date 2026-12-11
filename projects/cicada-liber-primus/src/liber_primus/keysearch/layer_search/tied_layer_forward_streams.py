"""Roadmap #154, step 2: the forward held streams through whole_segment_search.py's skip pipeline with
tied_phase_layer.py's tied layer on the text keys and the text controls; FORWARD_PART runs tier 1 or the rest as a
separate part.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.tied_layer_forward_streams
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
            label=f"tied layer {os.environ.get('FORWARD_PART', 'all')}",
            gpu=True,
            skip=True,
            windows=2,
            tied=True,
        )
    )
