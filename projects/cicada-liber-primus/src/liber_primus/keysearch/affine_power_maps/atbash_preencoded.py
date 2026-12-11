"""Roadmap #116: Atbash-pre-encoded English, whose only form not yet searched is c = -p - k, i.e. c = p + k on the
negated ciphertext: whole_segment_search.py's search in that one form on the negated whole segments. The word model
is the one ENGLISH_MODEL names: solved for #116, pooled for #120.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.atbash_preencoded
"""

import os

from liber_primus.keysearch.shared_engines import whole_segment_search as ws

# SCORER=cpu replays a round on #114's kernels; the GPU's results match them
GPU = os.environ.get("SCORER", "gpu") == "gpu"

if __name__ == "__main__":
    model = os.environ["ENGLISH_MODEL"]
    ws.main(
        run=ws.Run(
            model=model, texts="held", forms=("c = p + k",), negate=True, label=f"Atbash {model} English", gpu=GPU
        )
    )
