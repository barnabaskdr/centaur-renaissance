"""Roadmap #186: #122's tier-3 texts under #145's admitted transforms, in TIER3_PART i/n slices, through
whole_segment_search.py's two-window skip pipeline at #136's scale 4.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.key_family_tests.tier_texts_admitted_transforms
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    ws.main(
        run=ws.Run(
            model="pooled",
            texts="tier3admitted",
            forms=tuple(r91.FORMS),
            negate=False,
            label=f"tier-3 admitted, part {os.environ['TIER3_PART']}",
            gpu=True,
            scale=4,
            skip=True,
            windows=2,
            signs=False,
            named=False,
        )
    )
