"""Round #264: the macOS words file (web2) joined in file order as a running key, spelt greedily and as 3301's
converter spelt, a 30-rune prefilter at every offset in chunks and the skip beam on the eight heads beside permuted
copies, with a planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.macos_word_list
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

WEB2, PRE, TOP, CHUNK = Path("/usr/share/dict/web2"), 30, 8, 200_000
C = lp.LATIN.index("C")
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def streams() -> dict[str, np.ndarray]:
    """Return the web2 running keys spelt greedily and by the converter."""
    words = [w.upper() for w in WEB2.read_text(encoding="utf-8").split()]
    greedy = [r for w in words for r in runes(re.sub(r"[^A-Z]", "", w))]
    conv = [0 if r == C else r for w in words for r in runes(re.sub(r"[^A-Z]", "", re.sub(r"[VZ]", "F", w)))]
    return {"web2, greedy": np.array(greedy, dtype=np.int64), "web2, converter": np.array(conv, dtype=np.int64)}


def search(c: list[int], k: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Search a running key in chunks with the 30-rune prefilter and the skip beam."""
    best = (-99.0, "")
    head = np.array(c[:PRE])
    for sign in (1, -1):
        top: list[tuple[float, int]] = []
        for a in range(0, len(k) - PRE - len(c), CHUNK):
            win = np.lib.stride_tricks.sliding_window_view(k[a : a + CHUNK + PRE - 1], PRE)
            pre = model.score_batch((head[None, :] - sign * win) % lp.N)
            j = np.argsort(-pre)[:TOP]
            top = sorted(top + [(float(pre[x]), a + int(x)) for x in j], reverse=True)[:TOP]
        for _, off in top:
            sc, p = decrypt(c, k=k, off=off, sign=sign, model=model)
            if sc > best[0]:
                best = (sc, f"sign {sign:+d} offset {off} :: {lp.latin(p[:30])}")
    return best


def _work(item: tuple[str, np.ndarray, int, list[int], list[int]]) -> tuple:
    name, k, i, c, cn = item
    real, desc = search(c=c, k=k, model=d2.MODEL)
    null, _ = search(c=cn, k=k, model=d2.MODEL)
    return real, null, name, i, desc


def main() -> None:
    """Run the planted control and the web2 search on the heads and copies."""
    ss = streams()
    k = ss["web2, greedy"]
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=1_000_000), k=k, model=HELD)[0]
    lens = {n: len(v) for n, v in ss.items()}
    print(f"python {sys.version.split()[0]}; streams {lens}; control {ctrl:.3f}", flush=True)
    jobs = [(name, s, i, c, cn) for name, s in ss.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, jobs))
    k1.report(label=f"#264 web2 as running key, skip rule ({len(jobs)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
