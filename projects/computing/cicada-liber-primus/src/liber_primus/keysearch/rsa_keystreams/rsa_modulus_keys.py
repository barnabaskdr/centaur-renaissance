"""Round #363: the RSA moduli of 3301's primary key and subkey, parsed from the keyserver copy and checked against
their version 4 fingerprints, in #215's four forms through its cyclic search under the skip and F rules.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.rsa_modulus_keys
"""

import base64
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers import page_square_row_column_key as t21
from liber_primus.keysearch.rsa_keystreams.signature_integers import digits
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

KEY = lp.RAW / "pgp" / "key.asc"
PRINTS = {
    "primary": "6D854CD7933322A601C3286D181F01E57A35090F",  # gitleaks:allow (Cicada's public PGP fingerprint)
    "subkey": "DEC57731ACCBFD11EEBA13434D390ECF671DDEB1",  # gitleaks:allow (Cicada's public PGP fingerprint)
}


def packets(raw: bytes) -> list[tuple[int, bytes]]:
    """Walk OpenPGP packets, old and new headers without partial lengths (RFC 4880 section 4.2)."""
    out, at = [], 0
    while at < len(raw):
        b0 = raw[at]
        if b0 & 0x40:
            tag, n = b0 & 0x3F, raw[at + 1]
            if n < 192:
                head, size = 2, n
            elif n < 224:
                head, size = 3, ((n - 192) << 8) + raw[at + 2] + 192
            else:
                head, size = 6, int.from_bytes(raw[at + 2 : at + 6], "big")
        else:
            tag, lt = (b0 >> 2) & 0xF, b0 & 3
            w = (1, 2, 4)[lt]
            head, size = 1 + w, int.from_bytes(raw[at + 1 : at + 1 + w], "big")
        out.append((tag, raw[at + head : at + head + size]))
        at += head + size
    return out


def moduli() -> dict[str, int]:
    """Return the primary and subkey moduli parsed from the key file, verified by fingerprint."""
    text = KEY.read_text(encoding="ascii")
    body = text[text.index("\n\n") + 2 : text.index("-----END")]
    raw = base64.b64decode("".join(ln for ln in body.split() if not ln.startswith("=")))
    out = {}
    for tag, b in packets(raw):
        if tag not in (6, 14):
            continue
        fp = hashlib.sha1(b"\x99" + len(b).to_bytes(2, "big") + b).hexdigest().upper()
        name = next(n for n, f in PRINTS.items() if f == fp)
        bits = int.from_bytes(b[6:8], "big")
        out[name] = int.from_bytes(b[8 : 8 + (bits + 7) // 8], "big")
    return out


def keys(ms: dict[str, int]) -> dict[str, list[int]]:
    """Return each modulus as base-29 digits both ways, hex digits and bytes mod 29."""
    out = {}
    for name, n in ms.items():
        raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
        out[f"{name}, base 29 little-endian"] = digits(n=n)
        out[f"{name}, base 29 big-endian"] = digits(n=n)[::-1]
        out[f"{name}, hex digits"] = [int(h, 16) for h in raw.hex()]
        out[f"{name}, bytes mod 29"] = [b % lp.N for b in raw]
    return out


def main() -> None:
    """Search the four forms of each modulus under the skip rule, then under the F rule."""
    ms = moduli()
    if not set(ms) == set(PRINTS):
        raise ValueError("failed check: set(ms) == set(PRINTS)")
    ks = keys(ms)
    bits = {name: n.bit_length() for name, n in ms.items()}
    print(f"python {sys.version.split()[0]}; moduli {bits}; lengths {sorted(map(len, ks.values()))}", flush=True)
    ctrl = k1.controls()["K5"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [r for rs in pool.map(k1._work_cyclic, ks.items()) for r in rs]
        k1.report(label=f"#363 3301's moduli, skip rule ({len(ks)})", rows=rows, ctrl=ctrl)
        rows = [r for rs in pool.map(t21._work_f, ks.items()) for r in rs]
        k1.report(label=f"#363 3301's moduli, F rule ({len(ks)})", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
