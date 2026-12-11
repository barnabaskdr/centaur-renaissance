"""Round #579: Wolfram Engine's own word lists, WordData[] and DictionaryLookup[] in its order, joined as running keys,
spelt greedily and as 3301's converter spelt, through #264's chunked prefilter and skip beam on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.wolfram_word_lists
"""

import hashlib
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_running_keys import macos_word_list as r264
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

DIR = lp.RAW / "wolfram_words"
LISTS = ("WordData", "DictionaryLookup")


def stage_fetch() -> None:
    """Export each Wolfram word list to a text file with wolframscript."""
    DIR.mkdir(parents=True, exist_ok=True)
    for name in LISTS:
        p = DIR / f"{name}.txt"
        wl = f'Export["{p}", StringRiffle[{name}[], "\\n"], "Text", CharacterEncoding -> "UTF-8"]'
        subprocess.run(["wolframscript", "-code", wl], capture_output=True, text=True, check=True)
        b = p.read_bytes()
        print(f"{name}: {len(b.splitlines())} entries, {len(b)} bytes, sha256 {hashlib.sha256(b).hexdigest()}")


def streams() -> dict[str, np.ndarray]:
    """Return the running keys of each word list spelt greedily and by the converter."""
    out = {}
    for name in LISTS:
        ws = [re.sub(r"[^A-Z]", "", w.upper()) for w in (DIR / f"{name}.txt").read_text(encoding="utf-8").splitlines()]
        ws = [w for w in ws if w]
        greedy = [r for w in ws for r in runes(w)]
        conv = [0 if r == r264.C else r for w in ws for r in runes(re.sub(r"[VZ]", "F", w))]
        out[f"{name}, greedy"] = np.array(greedy, dtype=np.int64)
        out[f"{name}, converter"] = np.array(conv, dtype=np.int64)
    return out


def main() -> None:
    """At the fetch stage export the lists, otherwise run the control and the running-key search."""
    if os.environ["STAGE"] == "fetch":
        stage_fetch()
        return
    ss = streams()
    ctrl = []
    for name, k in ss.items():
        off = len(k) // 2
        ctrl.append(r264.search(c=k1.encipher(plain=r264.PLAIN[3][: d2.HEAD], k=k, off=off), k=k, model=r264.HELD)[0])
        print(f"{name}: {len(k)} key runes; control at offset {off} → {ctrl[-1]:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rules_clean("579")
    jobs = [(n, s, i, c, cn) for n, s in ss.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(r264._work, jobs))
    k1.report(
        label=f"#579 Wolfram word lists as running keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=min(ctrl)
    )


if __name__ == "__main__":
    sys.exit(main())
