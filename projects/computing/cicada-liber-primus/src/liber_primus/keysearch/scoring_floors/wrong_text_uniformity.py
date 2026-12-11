"""Roadmap #027.4: whether runes decrypted with a wrong text key are uniform, as round #024.1's floors assume,
comparing plaintext enciphered with one #008.2 stream and decrypted with another against uniform random texts.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.wrong_text_uniformity
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.calibration_and_nulls import detection_floor_ladder as ac3

TRIALS = 2000
LENGTH = 400
TOLERANCE = 0.02


def main() -> None:
    """Compare the IoC of wrong-text-key decryptions with that of uniform random texts."""
    rng = np.random.default_rng(3301)
    streams = [k for k in k1.text_streams().values() if len(k) > LENGTH]
    wrong, uniform = [], []
    for _ in range(TRIALS):
        a = int(rng.integers(len(ac3.PLAIN) - LENGTH))
        p = ac3.PLAIN[a : a + LENGTH]
        k, kw = (streams[i] for i in rng.integers(len(streams), size=2))
        ok, ow = (int(rng.integers(len(s) - LENGTH)) for s in (k, kw))
        wrong.append(lp.ioc((p + k[ok : ok + LENGTH] - kw[ow : ow + LENGTH]) % lp.N))
        uniform.append(lp.ioc(rng.integers(lp.N, size=LENGTH)))
    w, u = np.array(wrong), np.array(uniform)
    gap = w.mean() - u.mean()
    print(f"python {sys.version.split()[0]}; trials {TRIALS} of {LENGTH} runes; streams {len(streams)}")
    print(f"AF4 wrong text key IoC mean {w.mean():.4f} (sd {w.std():.4f}, 99th percentile {np.percentile(w, 99):.4f})")
    print(f"   uniform IoC mean {u.mean():.4f} (sd {u.std():.4f}, 99th percentile {np.percentile(u, 99):.4f})")
    print(f"   gap {gap:+.4f}; floors recomputed {abs(gap) > TOLERANCE}")


if __name__ == "__main__":
    main()
