"""Round #252: every locally held PGP clearsigned message of 3301, alone and joined, spelt greedily and as 3301's
converter spelt (C, V, Z as F), through #008.2's seven transforms both ways and its stream search on the heads
beside permuted copies, with a planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.pgp_message_keys
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

BEGIN, END = "-----BEGIN PGP SIGNED MESSAGE-----", "-----BEGIN PGP SIGNATURE-----"
C, F = lp.LATIN.index("C"), 0
HEX = re.compile(r"[0-9a-fA-F]{16,}")
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def messages() -> list[tuple[str, str]]:
    """Return the (source, body) text of each clearsigned message found under the raw 3301 folder."""
    out, seen = [], set()
    for path in sorted(p for p in (lp.RAW / "cicada3301").rglob("*") if p.is_file()):
        raw = path.read_bytes()
        if b"BEGIN PGP SIGNED MESSAGE" not in raw:
            continue
        # the year notes indent each armoured block as Markdown code
        text = "\n".join(ln.strip() for ln in raw.decode(encoding="utf-8", errors="ignore").splitlines())
        for block in text.split(BEGIN)[1:]:
            signed = block.split(END)[0] if END in block else ""
            if "\n\n" not in signed:
                continue
            body = signed[signed.index("\n\n") :]
            body = "\n".join(ln[2:] if ln.startswith("- ") else ln for ln in body.splitlines())
            # hex-armoured payloads (an MP3, JPEGs) are bytes, already searched as artefact streams, not message text
            body = "\n".join(ln for ln in body.splitlines() if not HEX.fullmatch(ln))
            letters = re.sub(r"[^A-Z]", "", body.upper())
            if len(letters) >= 40 and letters not in seen:
                seen.add(letters)
                out.append((path.relative_to(lp.RAW).as_posix(), body))
    return out


def spellings(text: str) -> dict[str, list[list[int]]]:
    """Return the greedy and converter spellings of a text as rune words."""
    greedy = [w for w in words(text) if w]
    conv = [w for w in words(re.sub(r"[VZvz]", "F", text)) if w]
    return {"greedy": greedy, "converter": [[F if r == C else r for r in w] for w in conv]}


def streams() -> dict[str, np.ndarray]:
    """Return the transform key streams for each message and the joined text."""
    ms = messages()
    texts = {f"message {j} ({src})": body for j, (src, body) in enumerate(ms)}
    texts["all messages joined"] = "\n".join(body for _, body in ms)
    out = {}
    for name, text in texts.items():
        for sp, ws in spellings(text=text).items():
            for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
                for t, k in k1.transforms(ws=w).items():
                    out[f"{name}, {sp}{direction} :: {t}"] = k.astype(np.int64)
    return out


def _work(item: tuple[str, np.ndarray]) -> list[tuple]:
    name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Run the planted control, then search every stream on the heads and report."""
    ss = streams()
    k = ss["all messages joined, greedy :: rune"]
    ctrl = e4.search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=300), k=k, model=HELD)[0]
    n_msg = sum(name.startswith("message") for name in ss) // 28
    print(
        f"python {sys.version.split()[0]}; messages {n_msg}; joined runes {len(k)}; streams {len(ss)}; "
        f"control {ctrl:.3f}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, ss.items(), chunksize=8) for r in rs]
    k1.report(label=f"#252 3301's signed messages as running keys ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
