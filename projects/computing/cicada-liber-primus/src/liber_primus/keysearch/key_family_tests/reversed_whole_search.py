"""Roadmap #117 on: whole_segment_search.py's search in all three forms under the word model ENGLISH_MODEL names.
KEY_TEXTS picks the streams (held, tier3, artefacts, images, pairs, spelling). SKIP=1 searches with
skip_aware_scorer.py and plants skipping controls, and WINDOWS=2 adds windows.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.key_family_tests.reversed_whole_search
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

# SCORER=cpu replays a round on #114's kernels; the GPU's results match them
GPU = os.environ.get("SCORER", "gpu") == "gpu"
# byte streams repeat blocks that crowd the prefilter; 4 lists hold all of #126's 40 planted offsets
BYTE_SCALE = 4

if __name__ == "__main__":
    model = os.environ["ENGLISH_MODEL"]
    texts = os.environ.get("KEY_TEXTS", "held")
    ws.main(
        run=ws.Run(
            model=model,
            texts=texts,
            forms=tuple(r91.FORMS),
            negate=False,
            label=f"{model} English",
            gpu=GPU,
            scale=BYTE_SCALE if texts in ("artefacts", "images") else 1,
            skip=os.environ.get("SKIP") == "1",
            windows=int(os.environ.get("WINDOWS", "1")),
        )
    )
