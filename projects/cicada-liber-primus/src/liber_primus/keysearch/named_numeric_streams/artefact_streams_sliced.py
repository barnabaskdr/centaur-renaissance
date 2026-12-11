"""Roadmap #180: 3301's own files and images, #124's artefact streams in ARTEFACT_PART i/n slices, through
whole_segment_search.py's two-window skip pipeline at #136's scale 4 with each word's key sign free (#161's search).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.named_numeric_streams.artefact_streams_sliced
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    ws.main(
        run=ws.Run(
            model="pooled",
            texts="artefacts",
            forms=tuple(r91.FORMS),
            negate=False,
            label=f"artefacts signed, part {os.environ['ARTEFACT_PART']}",
            gpu=True,
            scale=4,
            skip=True,
            windows=2,
            signs=True,
            named=False,
        )
    )
