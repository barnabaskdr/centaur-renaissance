"""Round #215: 3301's RSA signature integers, parsed from every distinct armoured signature held locally, and its key's
fingerprint and IDs, as base-29 digits both ways, hex digits and bytes mod 29; repeating keys through #008.5's
cyclic search under the skip rule and #207's F rule, with #207's K5 control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.signature_integers
"""

import base64
import binascii
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

ARMOUR = re.compile(r"-----BEGIN PGP SIGNATURE-----(.*?)-----END PGP SIGNATURE-----", re.S)
FINGERPRINT = "6D854CD7933322A601C3286D181F01E57A35090F"


def packet(raw: bytes) -> tuple[int, bytes]:
    """Return an OpenPGP packet's tag and body, old or new header format (RFC 4880 section 4.2)."""
    b0 = raw[0]
    if b0 & 0x40:
        n = raw[1]
        if n < 192:
            return b0 & 0x3F, raw[2 : 2 + n]
        if n < 224:
            m = ((n - 192) << 8) + raw[2] + 192
            return b0 & 0x3F, raw[3 : 3 + m]
        return b0 & 0x3F, raw[6 : 6 + int.from_bytes(raw[2:6], "big")]
    size = (1, 2, 4)[b0 & 3]
    return (b0 >> 2) & 0xF, raw[1 + size : 1 + size + int.from_bytes(raw[1 : 1 + size], "big")]


def signature_integer(body: bytes) -> int:
    """Return the first MPI of a v3 or v4 signature packet body (RFC 4880 section 5.2)."""
    if body[0] == 3:
        at = 19
    else:
        hashed = int.from_bytes(body[4:6], "big")
        unhashed = int.from_bytes(body[6 + hashed : 8 + hashed], "big")
        at = 8 + hashed + unhashed + 2
    bits = int.from_bytes(body[at : at + 2], "big")
    return int.from_bytes(body[at + 2 : at + 2 + (bits + 7) // 8], "big")


def signatures() -> tuple[dict[int, str], int]:
    """Return the distinct signature integers parsed from the armoured blocks, and the unparsed count."""
    out, failed = {}, 0
    for path in sorted(p for p in (lp.RAW / "cicada3301").rglob("*") if p.is_file()) + sorted(
        (lp.RAW / "iddqd" / "lp_outguessed").glob("*.txt")
    ):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for block in ARMOUR.findall(text):
            lines = [ln.strip() for ln in block.strip().splitlines()]
            body = (
                "".join(ln for ln in lines[lines.index("") + 1 :] if ln and not ln.startswith("="))
                if "" in lines
                else ""
            )
            try:
                tag, pkt = packet(base64.b64decode(body))
                n = signature_integer(pkt) if tag == 2 else 0
            except binascii.Error, IndexError, ValueError:
                n = 0
            if n:
                out.setdefault(n, path.relative_to(lp.RAW).as_posix())
            else:
                failed += 1
    return out, failed


def digits(n: int) -> list[int]:
    """Return n's base-29 digits, least significant first."""
    out = []
    while n:
        n, d = divmod(n, lp.N)
        out.append(d)
    return out


def keys() -> tuple[dict[str, list[int]], int]:
    """Return the four forms of every signature, fingerprint and key ID, and the unparsed count."""
    sigs, failed = signatures()
    numbers = {f"signature {j} ({src})": n for j, (n, src) in enumerate(sigs.items())}
    numbers |= {"fingerprint": int(FINGERPRINT, 16), "long key ID": int(FINGERPRINT[-16:], 16)}
    numbers["short key ID"] = int(FINGERPRINT[-8:], 16)
    out = {}
    for name, n in numbers.items():
        raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
        out[f"{name}, base 29 little-endian"] = digits(n=n)
        out[f"{name}, base 29 big-endian"] = digits(n=n)[::-1]
        out[f"{name}, hex digits"] = [int(h, 16) for h in raw.hex()]
        out[f"{name}, bytes mod 29"] = [b % lp.N for b in raw]
    return out, failed


def main() -> None:
    """Search every key form under the skip rule, then under the F rule, against the K5 control."""
    ks, failed = keys()
    sigs = sum(name.startswith("signature") for name in ks) // 4
    print(
        f"python {sys.version.split()[0]}; distinct signatures {sigs}; blocks not parsed {failed}; keys {len(ks)}; "
        f"lengths {min(map(len, ks.values()))}-{max(map(len, ks.values()))}",
        flush=True,
    )
    ctrl = k1.controls()["K5"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items(), chunksize=4) for r in rs]
        k1.report(label=f"#215 3301's signature numbers, skip rule ({len(ks)})", rows=rows, ctrl=ctrl)
        rows = [r for rs in pool.map(t21._work_f, ks.items(), chunksize=4) for r in rs]
        k1.report(label=f"#215 3301's signature numbers, F rule ({len(ks)})", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
