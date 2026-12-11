"""Roadmap #126: 40 controls planted in 3301's JPEG streams fix the top-list scale M at which every planted offset
ranks inside the 60-rune prefilter's list; #124's search then reruns on the JPEG streams with a list M times longer.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.image_control_scale
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.autokey_feedback import autokey_word_search as r91
from liber_primus.keysearch.per_word_shift import text_streams_interrupters as r99
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.planted_controls import artefact_byte_controls as r125
from liber_primus.keysearch.shared_engines import whole_segment_search as ws

CONTROLS, SCALES = 40, (2, 4, 8, 16, 32, 64)


def main() -> None:
    """Plant controls in the JPEG streams and report each planted offset's prefilter rank."""
    rng = np.random.default_rng(126)
    named, ks = r95.streams(), ws.text_streams(texts="images")
    plan, wnames = [], list(named)
    for s in range(CONTROLS):
        seg = int(rng.choice(r100.CONTROL_SEGMENTS))
        n = sum(map(len, lp.plain_segments()[seg]))
        fit = [name for name in ks if len(ks[name]) > n + r99.TOP]
        kname = fit[rng.integers(len(fit))]
        off = int(rng.integers(len(ks[kname]) - n))
        form = r125.RUN.forms[rng.integers(len(r125.RUN.forms))]
        plan.append(
            (r125.RUN, s, "text", seg, kname, off, form, int(rng.integers(1_000)), wnames[rng.integers(len(wnames))])
        )
    print(f"python {sys.version.split()[0]}; JPEG streams {len(ks)}; calibration controls {CONTROLS}", flush=True)
    with ProcessPoolExecutor(max_workers=ws.WORKERS_GPU) as pool:
        ratios = [rank / top for rank, top in pool.map(r125._rank, plan)]
    for p, x in zip(plan, ratios, strict=True):
        print(f"   control {p[1]}: {p[4]} offset {p[5]}; rank over list {x:.2f}")
    scale = next((m for m in SCALES if max(ratios) <= m), SCALES[-1])
    within = sum(x <= scale for x in ratios)
    print(f"scale: M {scale}; {within} of {CONTROLS} planted offsets within M·t; worst {max(ratios):.2f}", flush=True)
    ws.main(
        run=ws.Run(
            model="pooled", texts="images", forms=tuple(r91.FORMS), negate=False, label="images", gpu=True, scale=scale
        )
    )


if __name__ == "__main__":
    main()
