"""Round #509: LP2's statistics on real ciphers that resemble it, read as numbers only. Descriptive, no key search.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.real_cipher_analogues
"""

import html
import math
import re
from pathlib import Path

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.community_hypotheses import cipher_type_classifier as r194

DIR = lp.RAW / "analogues"
SHUFFLES, SEED, LAGS = 1000, 509, 30


def page(name: str) -> str:
    """Return a saved web page text with scripts, styles and tags stripped."""
    raw = (DIR / name).read_text(errors="ignore")
    return html.unescape(re.sub(r"<[^>]+>", "\n", re.sub(r"(?s)<(script|style).*?</\1>", "", raw)))


def letters(name: str) -> list[str]:
    """Return the uppercase letters as a one-text list."""
    return [re.sub(r"[^A-Z]", "", (DIR / name).read_text().upper())]


def letters_raw(name: str) -> list[str]:
    """Return the stripped text as a one-text list."""
    return [(DIR / name).read_text().strip()]


def noita() -> list[str]:
    """Nine lines of ASCII+32 trigram values; a value of 0 is a space, so lines are not stripped."""
    lines = [ln for ln in page("noita_data.html").split("\n") if 95 <= len(ln) <= 140 and re.search(r"[%\\^]", ln)]
    return lines[:9]


def feynman3() -> list[str]:
    """The page prints each cipher in 35-letter rows; rows 30 to 36 are Feynman 3, 231 letters."""
    rows = [ln.strip() for ln in page("feynman.html").split("\n") if re.fullmatch(r"[A-Z]{5,}", ln.strip())]
    return ["".join(rows[30:37])]


def kryptos() -> list[str]:
    """Return the Kryptos K4 text, with its four known letters prefixed."""
    rows = [ln.strip() for ln in page("k4.html").split("\n") if re.fullmatch(r"[A-Z?]{20,}", ln.strip())]
    return ["OBKR" + "".join(rows)]


def agapeyeff() -> list[str]:
    """Return the digits of the Agapeyeff cipher as a one-text list."""
    return ["".join(re.findall(r"\d", re.findall(r"(?:\d{5}\s+){5,}\d{0,5}", page("dagapeyeff.html"))[0]))]


def beale(i: int) -> list[list[str]]:
    """Return the numbers of the i-th Beale cipher as strings."""
    runs = re.findall(r"(?:\d+,\s*){30,}\d+", page("beale_tr.html"))
    return [[x.strip() for x in runs[i].split(",")]]


def ring() -> list[str]:
    """Return the letters of the ring cipher as a one-text list."""
    return [re.sub(r"\s", "", re.findall(r"(?:[A-Z]{5}\s+){10,}[A-Z]*", page("ring.html"))[0])]


def copiale() -> list[list[str]]:
    """Return the Copiale cipher tokens without comment lines or tokens containing a hash."""
    keep = [ln for ln in (DIR / "copiale-transcription.txt").read_text(errors="ignore").split("\n") if ln[:1] != "#"]
    return [[t for t in " ".join(keep).split() if "#" not in t]]


def voynich() -> tuple[list[list[str]], list[list[list[str]]]]:
    """Return the Voynich letter sequences and their word lists from the transcription."""
    words = []
    for ln in (DIR / "rf1b.txt").read_text(errors="ignore").split("\n"):
        if ln.startswith("<f") and ">" in ln:
            body = re.sub(r"<[^>]*>|@\d+;|[{}?]", "", ln.split(">", 1)[1])
            words += [list(w) for w in re.split(r"[.,\s]+", body) if re.fullmatch(r"[a-z]+", w)]
    return [[c for w in words for c in w]], [words]


def lp2() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return the unsolved segments as rune arrays and their word arrays."""
    parts, words = [], []
    segs = lp.segments()
    for i in lp.UNSOLVED:
        ws = [np.array(w) for w in segs[i][0] if w]
        parts.append(np.concatenate(ws))
        words += ws
    return parts, words


def counts(parts: list[np.ndarray], m: int, d: int) -> tuple[int, float]:
    """Return the observed lag-d repeats and their expected count from the symbol frequencies."""
    obs = sum(int((p[d:] == p[:-d]).sum()) for p in parts)
    f = np.bincount(np.concatenate(parts), minlength=m)
    n, pairs = f.sum(), sum(max(len(p) - d, 0) for p in parts)
    return obs, float((f * (f - 1)).sum() / (n * (n - 1)) * pairs)


def repeated_bigrams(c: np.ndarray, *, m: int, period: int = 1) -> int:
    """Return the number of repeated bigrams at the given period."""
    b = c[:-period] * m + c[period:]
    return len(b) - len(np.unique(b))


def poisson_cdf(k: int, *, mu: float) -> float:
    """Return the Poisson cumulative probability of at most k events at mean mu."""
    return sum(math.exp(-mu + i * math.log(mu) - math.lgamma(i + 1)) for i in range(k + 1)) if mu > 0 else 1.0


def reach(e: float) -> float:
    """Return the tail probability at the 1 percent line for expected count e."""
    line = -1
    while poisson_cdf(line + 1, mu=e) <= 0.01:
        line += 1
    return poisson_cdf(line, mu=0.19 * e) if line >= 0 else 0.0


def row(name: str, seqs: list, rng: np.random.Generator, words: list | None = None) -> dict:
    """Return one table row of LP2-style statistics for a sequence set, with nulls."""
    sym = sorted({s for q in seqs for s in q}, key=str)
    idx = {s: i for i, s in enumerate(sym)}
    parts = [np.array([idx[s] for s in q]) for q in seqs]
    m, c = len(sym), np.concatenate(parts)
    obs, e = counts(parts, m, 1)
    r = {d: counts(parts, m, d) for d in range(1, LAGS + 1)}
    z = {d: (o - x) / math.sqrt(x) for d, (o, x) in r.items() if x > 0}
    shuffled = 0
    for _ in range(SHUFFLES):
        shuffled += sum(int((a[1:] == a[:-1]).sum()) for a in map(rng.permutation, parts)) <= obs
    top = max(range(2, LAGS + 1), key=lambda d: abs(z.get(d, 0)))
    f = r194.features(c=c, m=m)
    print(
        f"{name}: n {len(c)} m {m} IoC {r194.ioc(c, m):.4f} doublets {obs} expected {e:.2f} r1 {obs / e:.3f} "
        f"r2 {r[2][0] / r[2][1]:.3f} z2 {z[2]:.2f} p {shuffled / SHUFFLES:.3f} reach {reach(e):.3f} top lag {top} z {z[top]:.2f} "
        f"maxcol {f[1]:.3f} bigramIoC {f[4]:.3f} trirep {f[5]:.2f} repbi {repeated_bigrams(c, m=m)}",
        flush=True,
    )
    out = {
        "name": name,
        "r1": obs / e,
        "r2": r[2][0] / r[2][1],
        "ioc": r194.ioc(c, m),
        "reach": reach(e),
        "c": c,
        "m": m,
    }
    if words is not None:
        ws = [np.array([idx[s] for s in w]) for w in words]
        inside = sum(int((w[1:] == w[:-1]).sum()) for w in ws)
        print(f"  within words {inside} of {obs}, r1 within {inside / counts(ws, m, 1)[1]:.3f}", flush=True)
    return out


def main() -> None:
    """Compute the table of the LP2 statistics for LP2, the Voynich and the real ciphers and print it."""
    rng = np.random.default_rng(SEED)
    parts, words = lp2()
    table = [row("LP2", [[int(x) for x in p] for p in parts], rng, [[int(x) for x in w] for w in words])]
    v, vw = voynich()
    texts = {
        "Z340": letters_raw("340.zodiac.txt"),
        "Z408": letters_raw("408.zodiac.txt"),
        "Feynman 1": letters("380.feynman1.txt"),
        "Feynman 2": letters("261.feynman2.txt"),
        "Feynman 3": feynman3(),
        "Chaocipher 1": letters("chaocipher-exhibit-1.ct.txt"),
        "Chaocipher 2": letters("chaocipher-exhibit-2.ct.txt"),
        "Chaocipher 3": letters("chaocipher-exhibit-3.ct.txt"),
        "Chaocipher 4": letters("chaocipher-exhibit-4.ct.txt"),
        "Copiale": copiale(),
        "Noita": noita(),
        "K4": kryptos(),
        "D'Agapeyeff": agapeyeff(),
        "Beale 1": beale(0),
        "Beale 3": beale(1),
        "Beale 2": beale(2),
        "Friedman Ring": ring(),
    }
    table += [row(k, s, rng) for k, s in texts.items()]
    table.append(row("Voynich", v, rng, vw[0]))
    z340 = next(t for t in table if t["name"] == "Z340")
    print(f"Z340 repeated bigrams at period 19: {repeated_bigrams(z340['c'], m=z340['m'], period=19)}")
    pt, ct = [Path(DIR / f"chaocipher-exhibit-1.{x}.txt").read_text().strip() for x in ("pt", "ct")]
    both = sum(pt[i] == pt[i + 1] and ct[i] == ct[i + 1] for i in range(len(ct) - 1))
    print(f"Chaocipher 1 doubled plaintext under doubled ciphertext: {both}")
    base = table[0]["r1"]
    close = {t["name"]: abs(t["r1"] - base) + abs(t["ioc"] - 1) + abs(t["r2"] - 1) for t in table}
    missed = {"Chaocipher 1", "Feynman 3"}  # their published values did not reproduce
    for t in sorted((t for t in table if t["name"] not in missed), key=lambda t: close[t["name"]]):
        print(f"C {close[t['name']]:.3f} {t['name']}{'' if t['reach'] >= 0.8 else ' (cannot show the deficit)'}")


if __name__ == "__main__":
    main()
