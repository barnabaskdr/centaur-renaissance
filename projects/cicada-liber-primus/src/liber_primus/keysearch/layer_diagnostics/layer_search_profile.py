"""Roadmap #154, step 1: one layered copy of #152's median stream searched on the longest unsolved segment, split into
the GPU first pass and the CPU rescorer, to show which part a speedup must cut.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_diagnostics.layer_search_profile
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.layer_search import circumference_divinity_layer as r152
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.shared_engines import skip_aware_scorer as sk
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

if __name__ == "__main__":
    ws.use(model="pooled")
    b = r152.bases()
    name = sorted(b, key=lambda n: len(b[n]))[len(b) // 2]
    k = b[name].astype(np.int64)
    segs = lp.segments()
    i = max(lp.UNSOLVED, key=lambda s: sum(map(len, segs[s][0])))
    c, widx = r100.whole(words=segs[i][0])
    c, widx = np.asarray(c), np.asarray(widx)
    print(f"python {sys.version.split()[0]}; {name} ({len(k):,}); segment {i} ({len(c)} runes)", flush=True)
    for rep in range(2):
        g = r = 0.0
        for form in r91.FORMS:
            t0 = time.time()
            offs = sk.candidates(family="text", c=c, widx=widx, k=k, form=form, excl=-1, scale=1, windows=2)
            t1 = time.time()
            sk.programme_at(c=c, widx=widx, k=k, form=form, offs=offs, excl=-1, slack=sk.SLACK, skips=True)
            g, r = g + t1 - t0, r + time.time() - t1
        print(f"pass {rep}: first pass {g:.2f} s, rescorer {r:.2f} s over {len(r91.FORMS)} forms", flush=True)
