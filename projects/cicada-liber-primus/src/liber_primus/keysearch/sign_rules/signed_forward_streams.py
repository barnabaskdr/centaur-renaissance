"""Roadmap #161: the forward held streams, in FORWARD_PART i/n slices, and with part 0 the named streams, through
whole_segment_search.py's skip pipeline with each word's key sign free (#160's prefilter and rescorer at 4 candidate
lists).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.sign_rules.signed_forward_streams
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    part = os.environ.get("FORWARD_PART", "0/1")
    ws.main(
        run=ws.Run(
            model="pooled",
            texts="forward",
            forms=tuple(r91.FORMS),
            negate=False,
            label=f"signed part {part}",
            gpu=True,
            scale=4,
            skip=True,
            windows=2,
            signs=True,
            named=part.startswith("0/"),
        )
    )
