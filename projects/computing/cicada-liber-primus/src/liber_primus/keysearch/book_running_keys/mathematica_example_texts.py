"""Round #577: Mathematica's ExampleData[Text] library as running keys, the texts a Mathematica user has to hand. Each
Latin-script text, spelt to runes as #008's, gives #008.2's seven streams forwards and reversed, searched at every
offset by #264's chunked prefilter and skip beam on the eight heads beside permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.mathematica_example_texts
"""

import hashlib
import os
import subprocess
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_running_keys import macos_word_list as r264
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

DIR = lp.RAW / "wolfram_exampledata"
# Not in a Latin script, so no speller of #008's applies.
SKIP = (
    "HomerOdysseyGreek",
    "TaoTehChingChinese",
    "UNHumanRightsChinese",
    "UNHumanRightsGreek",
    "UNHumanRightsJapanese",
    "UNHumanRightsKorean",
    "UNHumanRightsRussian",
)


def stage_fetch() -> None:
    """Export every ExampleData text through Mathematica to local text files."""
    DIR.mkdir(parents=True, exist_ok=True)
    wl = (
        f'dir = "{DIR}"; Do[n = ToString[e[[2]]]; '
        'Export[FileNameJoin[{dir, n <> ".txt"}], ExampleData[e], "Text", CharacterEncoding -> "UTF-8"]; Print[n], '
        '{e, ExampleData["Text"]}]; Print[$Version]'
    )
    out = subprocess.run(["wolframscript", "-code", wl], capture_output=True, text=True, check=True).stdout
    print(out.strip().splitlines()[-1])
    for p in sorted(DIR.glob("*.txt")):
        print(f"{p.stem}: {p.stat().st_size} bytes, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")


def streams() -> dict[str, np.ndarray]:
    """Return the rune key streams of each Latin-script example text, forwards and reversed."""
    out = {}
    for p in sorted(DIR.glob("*.txt")):
        if p.stem in SKIP:
            continue
        t = unicodedata.normalize("NFKD", p.read_text(encoding="utf-8")).encode("ascii", "ignore").decode()
        ws = [w for w in words(t) if w]
        for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
            for name, k in k1.transforms(ws=w).items():
                if len(k) > d2.HEAD + r264.PRE:
                    out[f"{p.stem}{direction} :: {name}"] = k.astype(np.int64)
    return out


def main() -> None:
    """At the fetch stage export the texts, otherwise run the control and the running-key search."""
    if os.environ["STAGE"] == "fetch":
        stage_fetch()
        return
    ss = streams()
    k = ss["AliceInWonderland :: rune"]
    ctrl = r264.search(c=k1.encipher(plain=r264.PLAIN[3][: d2.HEAD], k=k, off=20_000), k=k, model=r264.HELD)[0]
    print(f"python {sys.version.split()[0]}; {len(ss)} streams, {sum(map(len, ss.values()))} key runes", flush=True)
    print(f"control: Alice, rune stream at offset 20,000 → {ctrl:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    rules_clean("577")
    jobs = [(n, s, i, c, cn) for n, s in ss.items() for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(r264._work, jobs, chunksize=4))
    k1.report(label=f"#577 ExampleData texts as running keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    sys.exit(main())
