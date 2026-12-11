"""Roadmap #152: the CIRCUMFERENCE and DIVINITY layer search. `streams()` is whole_segment_search.py's `layer` family:
each held forward stream under #145's English-admitted transforms with each layer at each phase; `LAYER_STREAM`
narrows it to one base stream.
"""

import os

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.keysearch.per_word_shift import text_streams_marginal_scorer as r96

TRANSFORMS = ("rune", "prime", "phi(prime)", "word GP sum", "step")
LAYERS = ("FIRFUMFERENFE", "DIVINITY")


def bases() -> dict[str, np.ndarray]:
    """Return the held forward streams under the admitted transforms."""
    return {n: k for n, k in r96.streams().items() if " reversed ::" not in n and n.rsplit(" :: ", 1)[1] in TRANSFORMS}


def streams() -> dict[str, np.ndarray]:
    """Return every base stream with each layer added at each of its phases, or only LAYER_STREAM's when set."""
    one = os.environ.get("LAYER_STREAM", "")
    out = {}
    for name, k in bases().items():
        if one and name != one:
            continue
        for layer in LAYERS:
            lay = e1.key_array(name=layer, n=len(layer))
            for ph in range(len(layer)):
                out[f"{name} + {layer} phase {ph}"] = (k + lay[(ph + np.arange(len(k))) % len(lay)]).astype(np.int64)
    return out
