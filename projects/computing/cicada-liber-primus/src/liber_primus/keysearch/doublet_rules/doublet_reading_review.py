"""Round #358's review pass: arm A's word-position reading in full, beside permuted copies and proper nulls."""

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.doublet_rules.doublet_message_reading import best_reading, sequences, stream
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2

seq = sequences()
x = np.array(seq["word positions"])
print("word positions:", x.tolist())


def top(x, n=3):
    """Return the best-scoring Caesar and Atbash readings of a sequence with their scores."""
    forms = [(f"shift {s}", (x + s) % 29) for s in range(29)] + [(f"atbash {s}", (28 - x + s) % 29) for s in range(29)]
    sc = d2.MODEL.score_batch(np.array([f for _, f in forms]))
    return [(round(float(sc[j]), 3), forms[j][0], lp.latin(forms[j][1].tolist())) for j in np.argsort(-sc)[:n]]


for row in top(x):
    print("REAL", row)
rng = np.random.default_rng(3581)
for row in top(rng.permutation(x), 1):
    print("PERM1", row)
for row in top(rng.permutation(x), 1):
    print("PERM2", row)
real = best_reading(x, model=d2.MODEL)
perm = np.array([best_reading(rng.permutation(x), model=d2.MODEL) for _ in range(2000)])
_, w, _ = stream()
draw = np.array([best_reading(rng.choice(np.array(w), len(x)) % 29, model=d2.MODEL) for _ in range(2000)])
print(
    f"real {real:.3f}; permuted p {(perm >= real).mean():.4f} (mean {perm.mean():.3f}); drawn from all word positions p {(draw >= real).mean():.4f} (mean {draw.mean():.3f})"
)
