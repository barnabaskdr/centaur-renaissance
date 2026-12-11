"""Roadmap #190: #131's held texts, and the named streams in part 0, under English pre-encoded by Atbash, reversal or
the prime-value reordering (PREENC), in HELD_PART i/n slices, through whole_segment_search.py's two-window skip
pipeline at #136's scale 4.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.key_family_tests.atbash_reversal_texts
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    pre, part = os.environ["PREENC"], os.environ["HELD_PART"]
    model = {"atbash": "pooled", "reversed": "reversed-pooled", "prime": "prime-pooled"}[pre]
    ws.main(
        run=ws.Run(
            model=model,
            texts="held",
            forms=("c = p + k",) if pre == "atbash" else tuple(r91.FORMS),
            negate=pre == "atbash",
            label=f"pre-encoded {pre}, part {part}",
            gpu=True,
            scale=4,
            skip=True,
            windows=2,
            signs=False,
            named=part.startswith("0/"),
        )
    )
