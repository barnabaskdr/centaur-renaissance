"""Round #560: Anglo-Saxon Rune Poem key queues under page 56's streams. c = p + s*k_j + t*q, where q is the next rune
of p's own name or stanza (cycled per rune), or of one shared queue to which each plaintext rune appends its name. A
skip beam over offsets below 5,000 on the eight heads. Stages: control, real-names, real-stanzas, real-shared.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.rune_poem_queues
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.keysearch.autokey_feedback.word_level_autokey import STREAMS, heads
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, BEAM, OFFSETS, PRE, WIDE = lp.N, 4, 5000, 30, 128
NAMES = "FEOH UR THORN OS RAD CEN GYFU WENNE HAEGL NYD IS GER EOH PEORTH EOLHSECG SIGEL TIR BEORC EH MAN LAGU ING ETHEL DAEG AC AESC YR IAR EAR"
POEM = lp.RAW / "keytexts" / "runepoem.txt"


def runes(text: str) -> list[int]:
    """Return the runes of a rune-poem text, transliterating thorn and eth to TH."""
    t = (
        text.replace("þ", "th")
        .replace("ð", "th")
        .replace("Þ", "TH")
        .replace("Ð", "TH")
        .replace("æ", "ae")
        .replace("Æ", "AE")
    )
    return [r for w in spell(re.sub(r"[^A-Za-z ]", " ", t), spelling="cw") for r in w]


def stanzas() -> list[list[int]]:
    """The 29 stanzas of Dickins's 1915 text, in futhorc order; footnote marks and line numbers dropped."""
    t = POEM.read_text(encoding="utf-8")
    t = t[t.index("THE ANGLO-SAXON RUNIC POEM") :]
    t = t[: t.index("THE ANGLO-SAXON RUNIC POEM", 30)]
    out: list[list[str]] = []
    for ln in t.splitlines():
        m = re.match(r"^[\s​]*(\d+)\s+(\S.*)$", ln)
        if m and int(m[1]) < 100:
            out.append([m[2]])
        elif out:
            out[-1].append(ln)
    if len(out) != N:
        raise ValueError(f"{len(out)} stanzas")
    return [runes(re.sub(r"\[[^\]]*\]", " ", " ".join(s))) for s in out]


QUEUES = {"names": [runes(n) for n in NAMES.split()], "stanzas": stanzas()}


def encipher(plain: list[int], *, k: list[int], off: int, t: int, variant: str) -> list[int]:
    """Encipher with the next rune of the queue added to the key."""
    out, j, cnt, shared = [], off, [0] * N, []
    for i, p in enumerate(plain):
        if variant == "shared":
            q = shared[i] if i < len(shared) else 0
        else:
            qs = QUEUES[variant][p]
            q = qs[cnt[p] % len(qs)]
        c = (p + k[j] + t * q) % N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (p + k[j] + t * q) % N
            j += 1
        out.append(c)
        cnt[p] += 1
        shared += QUEUES["names"][p]
    return out


def decode(
    c: list[int], *, k: list[int], off: int, s: int, t: int, variant: str, model, width: int
) -> tuple[float, tuple]:
    """Decode a ciphertext by skip beam under the stream and the queue variant."""
    beams = [(0.0, off, (), (0,) * N, ())]
    table = QUEUES["names" if variant == "shared" else variant]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p, cnt, sh in beams:
            for jj, j2 in ((j, j + 1), (j + 1, j + 2)):
                if jj != j and not (i and ci != c[i - 1]):
                    continue
                target = (ci - s * k[jj]) % N
                if variant == "shared":
                    q = sh[i] if i < len(sh) else 0
                    cands = [((target - t * q) % N, q)]
                else:
                    cands = [
                        (x, q) for x in range(N) if (x + t * (q := table[x][cnt[x] % len(table[x])])) % N == target
                    ]
                for r, q in cands:
                    if jj != j and (r + s * k[j] + t * q) % N != c[i - 1]:
                        continue
                    inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                    cn = (*cnt[:r], cnt[r] + 1, *cnt[r + 1 :])
                    nxt.append((sc + float(inc), j2, (*p, r), cn, sh + tuple(table[r]) if variant == "shared" else sh))
        beams = sorted(nxt, key=lambda b: -b[0])[:width]
        if not beams:
            return -99.0, ()
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], variant: str, model) -> tuple[float, str]:
    """Per-rune queues branch too much for a 200-rune beam: they decide on the first PRE runes at width WIDE."""
    n, width = (len(c), BEAM) if variant == "shared" else (PRE, WIDE)
    best = (-99.0, "")
    for name, k in STREAMS.items():
        for s in (1, -1):
            for t in (1, -1):
                for off in range(OFFSETS):
                    sc, p = decode(c[:n], k=k, off=off, s=s, t=t, variant=variant, model=model, width=width)
                    if sc > best[0]:
                        best = (sc, f"{variant} {name} s {s:+d} t {t:+d} offset {off} :: {lp.latin(p[:30])}")
    return best


def work(job: tuple) -> tuple:
    """Search one head and its copy for one queue variant and return the real and null scores."""
    (i, c, cn, _), variant = job
    real, null = search(c, variant, d2.MODEL), search(cn, variant, d2.MODEL)
    return real[0], null[0], i, real[1]


def plant(job: tuple) -> str:
    """Plant one enciphered solved stretch and return whether the search recovers it."""
    variant, seed = job
    rng = np.random.default_rng(seed)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    s0, off, t = int(rng.integers(0, len(d2.plain[3]) - 200)), int(rng.integers(0, OFFSETS)), int(rng.choice([1, -1]))
    c = encipher(d2.plain[3][s0 : s0 + 200], k=STREAMS["phi(p)"], off=off, t=t, variant=variant)
    sc, desc = search(c, variant, held)
    return f"plant {variant} t {t:+d} offset {off}: best {sc:.3f} ({desc[:48]})"


def main() -> None:
    """Print the queue lengths and run the control or the real search for a queue variant."""
    stage = os.environ["STAGE"]
    print(f"queue lengths: names {sum(map(len, QUEUES['names']))}, stanzas {[len(q) for q in QUEUES['stanzas']]}")
    if stage == "control":
        jobs = [(v, 560 + i) for v in ("names", "stanzas", "shared") for i in range(4)]
        with ProcessPoolExecutor(max_workers=12) as pool:
            for line in pool.map(plant, jobs):
                print(line, flush=True)
        return
    rules_clean("560")
    variant = stage.removeprefix("real-")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(work, [(h, variant) for h in heads()]))
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"{variant}: heads {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}"
    )
    for r in sorted(rows, key=lambda r: -r[0]):
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[2]} {r[3]}", flush=True)


if __name__ == "__main__":
    main()
