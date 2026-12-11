"""Roadmap #175: the CIRCUMFERENCE and DIVINITY layer at any phase (tied_phase_layer.py's `anywhere`) over the forward
held streams in FORWARD_PART i/n slices through whole_segment_search.py's skip pipeline; NAMED=1 adds the named
streams.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.layer_any_phase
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
            label=f"layer at any phase, part {os.environ['FORWARD_PART']}",
            gpu=True,
            skip=True,
            windows=2,
            tied=True,
            named=os.environ.get("NAMED") == "1",
            anywhere=True,
        )
    )
