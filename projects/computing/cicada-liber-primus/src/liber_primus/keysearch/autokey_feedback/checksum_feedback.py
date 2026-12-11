"""Round #583: plaintext feedback through a running checksum. Each key is CRC-32 or Adler-32 of all plaintext so far,
mod 29, fed as rune indexes or as the runes' Latin letters, from the standard or a zero start; a cipher F may be
left unenciphered (a beam branch), and the checksum takes the plaintext either way. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.autokey_feedback.checksum_feedback
"""

import os
import zlib

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, BEAM = lp.N, 64
# (name, function, start value): zlib's own start, and the start that gives a zero internal register
SUMS = (
    ("CRC-32", zlib.crc32, 0),
    ("CRC-32 zero register", zlib.crc32, 0xFFFFFFFF),
    ("Adler-32", zlib.adler32, 1),
    ("Adler-32 zero", zlib.adler32, 0),
)
FORMS = {"index": lambda r: bytes([r]), "Latin": lambda r: lp.latin([r]).encode("ascii")}


def encipher(plain: list[int], *, fn, start: int, form, sign: int) -> list[int]:
    """Encipher with a key equal to the running checksum of the plaintext so far, mod 29."""
    st, out = start, []
    for r in plain:
        out.append((r + sign * (st % N)) % N)
        st = fn(form(r), st)
    return out


def decode(c: list[int], *, fn, start: int, form, sign: int, model: lp.NGram) -> tuple[float, list[int]]:
    """Beam over leaving each cipher F plain; the checksum state rides each branch."""
    beams = [(0.0, start, ())]
    for ci in c:
        nxt = []
        for sc, st, p in beams:
            opts = [(ci - sign * (st % N)) % N] + ([lp.F] if ci == lp.F else [])
            for r in dict.fromkeys(opts):
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), fn(form(r), st), (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    sc, _, p = beams[0]
    return sc / len(c), list(p)


def variants():
    """Yield every checksum, byte form, start and sign variant."""
    for name, fn, start in SUMS:
        for fname, form in FORMS.items():
            for sign in (1, -1):
                yield f"{name}, {fname} bytes, sign {sign:+d}", fn, start, form, sign


def main() -> None:
    """Run the control on every variant and, at the real stage, decode the heads."""
    stage = os.environ["STAGE"]
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for label, fn, start, form, sign in variants():
        c = encipher(plain=d2.plain[3][: d2.HEAD], fn=fn, start=start, form=form, sign=sign)
        sc, _ = decode(c=c, fn=fn, start=start, form=form, sign=sign, model=held)
        print(f"control {label}: {sc:.3f}; hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("583")
    rows = []
    for i, c, cn in d2.CIPHERS:
        for label, fn, start, form, sign in variants():
            sc, p = decode(c=c, fn=fn, start=start, form=form, sign=sign, model=d2.MODEL)
            scn, _ = decode(c=cn, fn=fn, start=start, form=form, sign=sign, model=d2.MODEL)
            rows.append((sc, scn, i, label, lp.latin(p[:30])))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}; "
        f"hits {int(((real >= d2.HIT) & (real > null.max())).sum())}",
        flush=True,
    )
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[2]} {r[3]} :: {r[4]}", flush=True)


if __name__ == "__main__":
    main()
