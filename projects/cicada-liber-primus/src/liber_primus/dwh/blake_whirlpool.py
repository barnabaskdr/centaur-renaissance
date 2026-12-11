"""Roadmap #169: BLAKE-512 (the SHA-3 finalist, 16 rounds) and Whirlpool (ISO/IEC 10118-3) in pure Python from their
specifications, neither being in hashlib, checked against published vectors (BLAKE's from its specification and
Wikipedia page, Whirlpool's from OpenSSL's ISO set) before any use.
Usage: lab.py run cicada-liber-primus liber_primus.dwh.blake_whirlpool
"""

MASK = (1 << 64) - 1
BLAKE_IV = (
    0x6A09E667F3BCC908, 0xBB67AE8584CAA73B, 0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
    0x510E527FADE682D1, 0x9B05688C2B3E6C1F, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179,
)  # fmt: skip
# the first digits of pi, as BLAKE-512's constants
BLAKE_C = (
    0x243F6A8885A308D3, 0x13198A2E03707344, 0xA4093822299F31D0, 0x082EFA98EC4E6C89,
    0x452821E638D01377, 0xBE5466CF34E90C6C, 0xC0AC29B7C97C50DD, 0x3F84D5B5B5470917,
    0x9216D5D98979FB1B, 0xD1310BA698DFB5AC, 0x2FFD72DBD01ADFB7, 0xB8E1AFED6A267E96,
    0xBA7C9045F12C7F99, 0x24A19947B3916CF7, 0x0801F2E2858EFC16, 0x636920D871574E69,
)  # fmt: skip
SIGMA = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
    (11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4),
    (7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
    (9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13),
    (2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
    (12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11),
    (13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
    (6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5),
    (10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0),
)
STEPS = ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
         (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14))  # fmt: skip


def _rot(x: int, *, n: int) -> int:
    return ((x >> n) | (x << (64 - n))) & MASK


def _blake_block(h: list[int], *, block: bytes, t: int) -> None:
    m = [int.from_bytes(block[8 * i : 8 * i + 8], "big") for i in range(16)]
    v = h[:] + list(BLAKE_C[:4]) + [t & MASK ^ BLAKE_C[4], t & MASK ^ BLAKE_C[5], t >> 64 ^ BLAKE_C[6]]
    v.append(t >> 64 ^ BLAKE_C[7])
    for r in range(16):
        s = SIGMA[r % 10]
        for i, (a, b, c, d) in enumerate(STEPS):
            x, y = s[2 * i], s[2 * i + 1]
            v[a] = (v[a] + v[b] + (m[x] ^ BLAKE_C[y])) & MASK
            v[d] = _rot(v[d] ^ v[a], n=32)
            v[c] = (v[c] + v[d]) & MASK
            v[b] = _rot(v[b] ^ v[c], n=25)
            v[a] = (v[a] + v[b] + (m[y] ^ BLAKE_C[x])) & MASK
            v[d] = _rot(v[d] ^ v[a], n=16)
            v[c] = (v[c] + v[d]) & MASK
            v[b] = _rot(v[b] ^ v[c], n=11)
    for i in range(8):
        h[i] ^= v[i] ^ v[i + 8]


def blake512(data: bytes) -> str:
    """Return BLAKE-512's hex digest, with a zero salt."""
    bits, h = 8 * len(data), list(BLAKE_IV)
    pad = data + b"\x80"
    pad += b"\x00" * ((112 - len(pad)) % 128)
    pad = pad[:-1] + bytes([pad[-1] | 1]) + bits.to_bytes(16, "big")
    for k in range(0, len(pad), 128):
        # the counter holds the message bits up to this block's end, and 0 for a block of padding alone
        _blake_block(h, block=pad[k : k + 128], t=0 if 8 * k >= bits else min(bits, 8 * (k + 128)))
    return b"".join(x.to_bytes(8, "big") for x in h).hex()


def _gmul(a: int, *, b: int) -> int:
    out = 0
    while b:
        if b & 1:
            out ^= a
        a = (a << 1) ^ (0x11D if a & 0x80 else 0)
        b >>= 1
    return out


def _sbox() -> list[int]:
    e = (0x1, 0xB, 0x9, 0xC, 0xD, 0x6, 0xF, 0x3, 0xE, 0x8, 0x7, 0x4, 0xA, 0x2, 0x5, 0x0)
    r = (0x7, 0xC, 0xB, 0xD, 0xE, 0x4, 0x9, 0xF, 0x6, 0x3, 0x8, 0xA, 0x2, 0x5, 0x1, 0x0)
    ei = [e.index(i) for i in range(16)]
    out = []
    for u in range(256):
        a, b = e[u >> 4], ei[u & 15]
        x = r[a ^ b]
        out.append(e[a ^ x] << 4 | ei[b ^ x])
    return out


SBOX = _sbox()
# each byte's contribution to a whole output row under MixRows with circ(1, 1, 4, 1, 8, 5, 2, 9)
_ROW = [
    [[_gmul(SBOX[x], b=(1, 1, 4, 1, 8, 5, 2, 9)[(j - k) % 8]) for j in range(8)] for x in range(256)] for k in range(8)
]
_RC = [[SBOX[8 * r + j] for j in range(8)] for r in range(10)]


def _rho(a: list[list[int]], *, key: list[list[int]]) -> list[list[int]]:
    out = []
    for i in range(8):
        row = list(key[i])
        for k in range(8):
            contrib = _ROW[k][a[(i - k) % 8][k]]
            for j in range(8):
                row[j] ^= contrib[j]
        out.append(row)
    return out


def whirlpool(data: bytes) -> str:
    """Return Whirlpool's hex digest (the final 2003 version)."""
    bits = 8 * len(data)
    pad = data + b"\x80"
    pad += b"\x00" * ((32 - len(pad)) % 64) + bits.to_bytes(32, "big")
    h = [[0] * 8 for _ in range(8)]
    for k in range(0, len(pad), 64):
        m = [list(pad[k + 8 * i : k + 8 * i + 8]) for i in range(8)]
        key = h
        st = [[m[i][j] ^ key[i][j] for j in range(8)] for i in range(8)]
        for r in range(10):
            key = _rho(key, key=[_RC[r]] + [[0] * 8 for _ in range(7)])
            st = _rho(st, key=key)
        h = [[st[i][j] ^ h[i][j] ^ m[i][j] for j in range(8)] for i in range(8)]
    return bytes(x for row in h for x in row).hex()


FOX = b"The quick brown fox jumps over the lazy dog"
VECTORS = {
    blake512: {
        b"": "a8cfbbd73726062df0c6864dda65defe58ef0cc52a5625090fa17601e1eecd1b"
        "628e94f396ae402a00acc9eab77b4d4c2e852aaaa25a636d80af3fc7913ef5b8",
        FOX: "1f7e26f63b6ad25a0896fd978fd050a1766391d2fd0471a77afb975e5034b7ad"
        "2d9ccf8dfb47abbbe656e1b82fbc634ba42ce186e8dc5e1ce09a885d41f43451",
        # the specification's appendix C.3 examples: one zero byte, and 144 zero bytes over two blocks
        b"\x00": "97961587f6d970faba6d2478045de6d1fabd09b61ae50932054d52bc29d31be4"
        "ff9102b9f69e2bbdb83be13d4b9c06091e5fa0b48bd081b634058be0ec49beb3",
        bytes(144): "313717d608e9cf758dcb1eb0f0c3cf9fc150b2d500fb33f51c52afc99d358a2f"
        "1374b8a38bba7974e7f6ef79cab16f22ce1e649d6e01ad9589c213045d545dde",
    },
    whirlpool: {
        b"": "19fa61d75522a4669b44e39c1d2e1726c530232130d407f89afee0964997f7a7"
        "3e83be698b288febcf88e3e03c4f0757ea8964e59b63d93708b138cc42a66eb3",
        b"abc": "4e2448a4c6f486bb16b6562c73b4020bf3043e3a731bce721ae1b303d97e6d4c"
        "7181eebdb6c57e277d0e34957114cbd6c797fc9d95d8b582d225292076d4eef5",
        FOX: "b97de512e91e3828b40d2b0fdce9ceb3c4a71f9bea8d88e75c4fa854df36725f"
        "d2b52eb6544edcacd6f8beddfea403cb55ae31f03ad62a5ef54e42ee82c3fb35",
    },
}


def check() -> dict[str, bool]:
    """Return whether each function reproduces every published vector."""
    return {f.__name__: all(f(m) == h for m, h in v.items()) for f, v in VECTORS.items()}


if __name__ == "__main__":
    print(check())
