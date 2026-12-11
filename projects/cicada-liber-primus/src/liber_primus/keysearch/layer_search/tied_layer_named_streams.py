"""Roadmap #171: the named streams with tied_phase_layer.py's tied layer through whole_segment_search.py's skip
pipeline; the text family is cut to one forward stream, FORWARD_PART=0/51, so that its controls can still be
planted.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.tied_layer_named_streams
"""

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    ws.main(
        run=ws.Run(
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
    )
