"""Roadmap #192: #131's held texts, and the named streams in part 0, scored as Latin or Old English plaintext (LANG),
in HELD_PART i/n slices, through whole_segment_search.py's two-window skip pipeline at #136's scale 4.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.language_models.latin_old_english_plaintext
"""

import os

from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    lang, part = os.environ["LANG"], os.environ["HELD_PART"]
    ws.main(
        run=ws.Run(
            model=lang,
            texts="held",
            forms=tuple(r91.FORMS),
            negate=False,
            label=f"{lang}, part {part}",
            gpu=True,
            scale=4,
            skip=True,
            windows=2,
            signs=False,
            named=part.startswith("0/"),
        )
    )
