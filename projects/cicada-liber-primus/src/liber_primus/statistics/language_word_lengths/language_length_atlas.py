"""Round #520: which languages' word lengths fit LP2's? Word breaks survive the cipher, so each cipher word keeps its
plaintext rune count. Each New Testament and held corpus, spelt in runes, gets a first-order chain over length
classes. Gates: solved pages and a novel block pick English. Stages: screen, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.language_length_atlas
"""

import os
import re
import unicodedata
import zipfile

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english, words
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import page_alignment_battery as b

BIBLES = lp.RAW / "corpora" / "ebible"
NT = {
    "MAT",
    "MRK",
    "LUK",
    "JHN",
    "ACT",
    "ROM",
    "1CO",
    "2CO",
    "GAL",
    "EPH",
    "PHP",
    "COL",
    "1TH",
    "2TH",
    "1TI",
    "2TI",
    "TIT",
    "PHM",
    "HEB",
    "JAS",
    "1PE",
    "2PE",
    "1JN",
    "2JN",
    "3JN",
    "JUD",
    "REV",
}
CORPORA = lp.RAW / "corpora"
GUT = lp.RAW / "gutenberg"
CLASSES = 8
BLOCK, BOOTS = 50, 2000
STEP, BAR = 500, 3.61  # one-sided z at 0.5% over 33 models
# eBible translation ids, the oldest public-domain New Testament held per language; ron1924 is in Cyrillic script.
LANGS: list[str] = [
    "eng-kjv",
    "latVUC",
    "fin",
    "hun",
    "deu1912",
    "nld",
    "isl",
    "swe",
    "dan1931",
    "noblb",
    "fraLSG",
    "ita1885",
    "spaRV1909",
    "porbr2018",
    "ron1924",
    "polubg",
    "ces1613",
    "russyn",
    "ukr1871",
    "grcbyz",
    "heb",
    "turobt",
    "lit",
    "epo",
    "tglulb",
    "ind",
    "vie1934",
    "hrv",
]
HELD = {
    "Old English (Beowulf)": ("gutenberg", "pg9701.txt"),
    "Latin (Caesar)": ("gutenberg", "pg218.txt"),
    "Middle English (Chaucer)": ("corpora/middle", "pg22120.txt"),
    "Early modern English (Burton)": ("corpora/early", "pg10800.txt"),
    "Esperanto (Gutenberg)": ("corpora/esperanto", "pg8224.txt"),
}
GREEK = dict(
    zip(
        "αβγδεζηθικλμνξοπρσςτυφχψω",
        [
            "A",
            "B",
            "G",
            "D",
            "E",
            "Z",
            "E",
            "TH",
            "I",
            "K",
            "L",
            "M",
            "N",
            "X",
            "O",
            "P",
            "R",
            "S",
            "S",
            "T",
            "U",
            "PH",
            "CH",
            "PS",
            "O",
        ],
        strict=True,
    )
)
CYRILLIC = dict(
    zip(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ",
        [
            "A",
            "B",
            "V",
            "G",
            "D",
            "E",
            "E",
            "ZH",
            "Z",
            "I",
            "I",
            "K",
            "L",
            "M",
            "N",
            "O",
            "P",
            "R",
            "S",
            "T",
            "U",
            "F",
            "KH",
            "TS",
            "CH",
            "SH",
            "SHCH",
            "_",
            "Y",
            "_",
            "E",
            "IU",
            "IA",
            "I",
            "I",
            "IE",
            "G",
        ],
        strict=True,
    )
)
HEBREW = dict(
    zip(
        "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
        [
            "_",
            "B",
            "G",
            "D",
            "H",
            "V",
            "Z",
            "CH",
            "T",
            "I",
            "K",
            "K",
            "L",
            "M",
            "M",
            "N",
            "N",
            "S",
            "_",
            "P",
            "P",
            "TS",
            "TS",
            "C",
            "R",
            "SH",
            "T",
        ],
        strict=True,
    )
)


def latinise(text: str) -> str:
    """Transliterate Greek, Cyrillic and Hebrew letters; aleph, ayin and the hard and soft signs are dropped."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    table = GREEK | CYRILLIC | HEBREW
    return "".join(table.get(c, c).replace("_", "") for c in text)


def bible(tid: str) -> list[int]:
    """Return the word lengths of a language New Testament in runes."""
    raw = zipfile.ZipFile(BIBLES / f"{tid}_vpl.zip").read(f"{tid}_vpl.txt").decode("utf-8")
    verses = [ln.split(" ", 2)[2] for ln in raw.splitlines() if ln[:3] in NT and ln.count(" ") >= 2]
    text = re.sub(r"\[[^\]]*\]", " ", " ".join(verses))
    return [len(w) for w in words(latinise(text)) if w]


def held(folder: str, name: str) -> list[int]:
    """Return the word lengths of a held corpus in runes."""
    t = (lp.RAW / folder / name).read_text(encoding="utf-8")
    t = t[t.index("*** START") : t.index("*** END")]
    return [len(w) for w in words(re.sub(r"\[[^\]]*\]", " ", t.split("\n", 1)[1])) if w]


def classes(lengths: list[int] | np.ndarray) -> np.ndarray:
    """Cap word lengths at the class limit and shift them to zero-based classes."""
    return np.minimum(np.asarray(lengths), CLASSES) - 1


def chain(lengths: list[int]) -> np.ndarray:
    """Return log P(class | previous class), add-half smoothed."""
    c = classes(lengths)
    t = np.bincount(c[:-1] * CLASSES + c[1:], minlength=CLASSES**2).reshape(CLASSES, CLASSES) + 0.5
    return np.log(t / t.sum(axis=1, keepdims=True))


def per_word(c: np.ndarray, *, model: np.ndarray) -> float:
    """Return the mean log likelihood per word of a length sequence under a chain."""
    return float(model[c[:-1], c[1:]].mean())


def ranking(c: np.ndarray, *, models: dict[str, np.ndarray]) -> list[tuple[str, float]]:
    """Rank the models by per-word likelihood of the sequence, best first."""
    return sorted(((k, per_word(c, model=m)) for k, m in models.items()), key=lambda kv: -kv[1])


def boot_ranks(c: np.ndarray, *, models: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, list[float]]:
    """Share of block-bootstrap replicates in which each model ranks first and in the top five."""
    names, mats = list(models), np.array(list(models.values()))
    starts = np.arange(0, len(c) - BLOCK, BLOCK)
    first, five = np.zeros(len(names)), np.zeros(len(names))
    for _ in range(BOOTS):
        pick = rng.choice(starts, len(starts))
        pairs = np.concatenate([np.stack([c[s : s + BLOCK - 1], c[s + 1 : s + BLOCK]], 1) for s in pick])
        score = mats[:, pairs[:, 0], pairs[:, 1]].mean(axis=1)
        order = np.argsort(-score)
        first[order[0]] += 1
        five[order[:5]] += 1
    return {names[i]: [first[i] / BOOTS, five[i] / BOOTS] for i in np.argsort(-five)[:10]}


def models() -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Fit a word-length chain to every language and held text."""
    texts = {s: bible(s) for s in LANGS} | {k: held(*v) for k, v in HELD.items()}
    return {k: chain(v) for k, v in texts.items()}, texts


def lp2() -> np.ndarray:
    """Return the unsolved word lengths as classes."""
    segs = lp.segments()
    return classes([len(w) for i in lp.UNSOLVED for w in segs[i][0]])


def solved() -> np.ndarray:
    """Return the solved word lengths as classes."""
    return classes([len(w) for ws in lp.plain_segments() for w in ws])


def stage_screen() -> None:
    """Rank the languages for the solved pages and a novel block as controls."""
    ms, texts = models()
    print(f"models: {len(ms)}; words per text {min(map(len, texts.values()))} to {max(map(len, texts.values()))}")
    bibles = {k: ms[k] for k in LANGS}
    for name, c in (("solved pages", solved()), ("novel block", classes(_novel()))):
        top = ranking(c, models=bibles)
        print(f"gate, {name} ({len(c)} words), Bible set: {[(k, round(v, 3)) for k, v in top[:5]]}")
        top = ranking(c, models=ms)
        print(f"   all models: {[(k, round(v, 3)) for k, v in top[:5]]}")
    hits = 0
    for s in LANGS:
        half = len(texts[s]) // 2
        fit = {k: ms[k] for k in LANGS if k != s} | {s: chain(texts[s][:half])}
        top = ranking(classes(texts[s][half:]), models=fit)[0][0]
        hits += top == s
        if top != s:
            print(f"   power miss: {s} second half ranks {top} first")
    print(f"power: {hits} of {len(LANGS)} Bibles pick their own first half from their second half", flush=True)


def own_null(lengths: list[int], *, size: int) -> tuple[np.ndarray, float, float]:
    """Chain fitted on the first half; mean and sd of block scores of the given size over the second half."""
    half = len(lengths) // 2
    model, c = chain(lengths[:half]), classes(lengths[half:])
    scores = [per_word(c[i : i + size], model=model) for i in range(0, len(c) - size + 1, STEP)]
    return model, float(np.mean(scores)), float(np.std(scores))


def exclusion(c: np.ndarray, *, texts: dict[str, list[int]]) -> dict[str, float]:
    """z of a word sequence under each model against that model's own held-out blocks of the same size."""
    out = {}
    for k, v in texts.items():
        model, mu, sd = own_null(v, size=len(c))
        out[k] = round((per_word(c, model=model) - mu) / sd, 2)
    return dict(sorted(out.items(), key=lambda kv: kv[1]))


def stage_exclude() -> None:
    """Print the languages each control excludes by its exclusion z."""
    _, texts = models()
    for name, c in (("solved pages", solved()), ("novel block", classes(_novel()))):
        z = exclusion(c, texts=texts)
        print(
            f"control, {name}: excluded {[k for k, v in z.items() if v < -BAR]}; English z {z['eng-kjv']}", flush=True
        )
        print(f"   all z: {z}")
    size, hits, rows = len(lp2()), 0, []
    eng = texts["eng-kjv"]
    for k in LANGS[1:]:
        v = texts[k]
        block = classes(v[len(v) // 2 : len(v) // 2 + size])
        z = exclusion(block, texts={"eng-kjv": eng})["eng-kjv"]
        hits += z < -BAR
        rows.append((k, z))
    print(
        f"power: {hits} of {len(LANGS) - 1} other-language blocks of {size} words exclude English: {rows}", flush=True
    )


def _novel() -> list[int]:
    w = english()
    return [len(x) for x in w[20000 : 20000 + len(lp2())]]


def stage_real() -> None:
    """Rank the languages for LP2 once the rules are clean."""
    b.rules_clean("520")
    ms, _ = models()
    c = lp2()
    print(f"LP2: {len(c)} words")
    top = ranking(c, models=ms)
    print("ranking:", [(k, round(v, 3)) for k, v in top])
    print("bootstrap share first, top five:", boot_ranks(c, models=ms, rng=np.random.default_rng(5200)))
    print("solved pages, same bootstrap:", boot_ranks(solved(), models=ms, rng=np.random.default_rng(5201)))
    z = exclusion(c, texts=models()[1])
    print(f"exclusion at z below -{BAR}: {[k for k, v in z.items() if v < -BAR]}")
    print(f"   all z: {z}")


def stage_follow() -> None:
    """Post hoc, descriptive: mean word length and class shares for LP2 beside the solved pages and four texts."""
    _, texts = models()
    rows = {"LP2": lp2() + 1, "solved pages": solved() + 1}
    rows |= {k: classes(texts[k]) + 1 for k in ("eng-kjv", "Early modern English (Burton)", "dan1931", "ces1613")}
    for k, c in rows.items():
        share = np.bincount(c - 1, minlength=CLASSES) / len(c)
        print(f"{k}: mean class {c.mean():.2f}; shares 1..8+ {np.round(share, 3).tolist()}")


def main() -> None:
    """Run the STAGE env stage: screen, exclude, real or follow."""
    {"screen": stage_screen, "exclude": stage_exclude, "real": stage_real, "follow": stage_follow}[
        os.environ["STAGE"]
    ]()


if __name__ == "__main__":
    main()
