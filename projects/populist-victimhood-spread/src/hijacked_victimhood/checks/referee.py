"""Post-hoc checks the 2026-11-29 cold read of paper.md asked for, none preregistered: masked recodes a sample with
names masked (and a strict codebook without examples); footer recodes Orbán pages without the footer; score compares
them with the census; aligned refits on 2019-20 alone; terms splits Trump by term.
Arguments: masked|footer|score|aligned|terms"""

import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hijacked_victimhood.census.trump_held import _logit
from hijacked_victimhood.checks.victimiser import _wilson
from hijacked_victimhood.coding.code_llm import HV_STRICT, HV_VARIANTS, _claude_speech

OUT = Path("out")
SEED, PER_LEADER, FOOTER_N, BOOT = 20261130, 40, 80, 2000
CENSUS = {
    "Orbán": (["pilot", "held"], ["pilot_strict_claude", "held_strict_claude"], "orban_broad_claude"),
    "Trump": (["trump", "trump_held"], ["trump_strict_claude", "trump_held_strict_claude"], "trump_broad_claude"),
    "Bolsonaro": (["bolsonaro"], ["bolsonaro_strict_claude"], "bolsonaro_broad_claude"),
    "Erdoğan": (["erdogan"], ["erdogan_strict_claude"], "erdogan_broad_claude"),
    "Putin": (["putin"], ["putin_strict_claude"], "putin_broad_claude"),
    "Modi": (["modi"], ["modi_strict_claude"], "modi_broad_claude"),
}
# The speaker's own names and country words in the coded language, replaced before coding.
MASKS = {
    "Orbán": [r"Viktor Orbán", r"Orbán", r"Orban", r"Hungar(y|ian|ians)", r"Magyar\w*", r"Fidesz"],
    "Trump": [r"Donald (J\. )?Trump", r"Trump", r"Americans?", r"America", r"United States", r"U\.S\.", r"USA"],
    "Bolsonaro": [r"Jair (Messias )?Bolsonaro", r"Bolsonaro", r"Brasil\w*", r"brasileir[oa]s?"],
    "Erdoğan": [r"Recep Tayyip Erdoğan", r"Erdoğan", r"Türkiye\w*", r"Türk\w*", r"AK Parti\w*"],
    "Putin": [r"Vladimir Putin", r"Putin", r"Russian?s?", r"Russia", r"Russian Federation"],
    "Modi": [r"Narendra Modi", r"Modi", r"Indians?", r"India", r"Bharat\w*", r"BJP"],
}
# The strict codebook with its named examples removed, so no villain is taken from Orbán's or Trump's rhetoric.
NEUTRAL = (
    "Hijacked victimhood (HV), strict: a strategic-victimhood passage whose victimiser is a marginalised or "
    "subaltern group, or an elite or opposition cast as that group's enabler or as imposing its rights claims, with "
    "the in-group framed as morally righteous against it. Aggression by a foreign state alone is not HV."
)
CODEBOOKS = {"strict": HV_STRICT, "broad": HV_VARIANTS["broad"], "neutral": NEUTRAL}
FOOTER = re.compile(r"\n\n(Related articles|Be the first to receive About Hungary)")


def _rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines() if line.strip()]


def _census() -> dict[str, list[dict]]:
    out = {}
    for leader, (samples, strict_files, broad_file) in CENSUS.items():
        broad = {r["slug"]: r["hv"] for r in _rows(broad_file)}
        strict = {r["slug"]: r["hv"] for f in strict_files for r in _rows(f)}
        texts = {r["slug"]: r for f in samples for r in _rows(f"{f}_sample")}
        out[leader] = [{**texts[s], "strict": strict[s], "broad": b} for s, b in broad.items()]
    return out


def _mask(leader: str, *, text: str) -> str:
    for pat in MASKS[leader]:
        text = re.sub(rf"\b{pat}\b", "[X]", text)
    return text


def _code(path: Path, *, jobs: list[tuple[str, str, str]]) -> None:
    done = {(r["slug"], r["codebook"]) for r in _rows(path.stem)} if path.exists() else set()
    todo = [j for j in jobs if j[:2] not in done]
    with ThreadPoolExecutor(max_workers=6) as ex, path.open("a") as f:
        labs = ex.map(lambda j: _claude_speech("the main speaker", text=j[2], variant=j[1]), todo)
        for (slug, book, _), lab in zip(todo, labs, strict=True):
            f.write(json.dumps({"slug": slug, "codebook": book, **lab}) + "\n")
            f.flush()
    print(f"{path.name}: {len(done) + len(todo)} labels", file=sys.stderr)


def masked() -> None:
    """Code PER_LEADER seeded speeches per leader, name and country masked, under all three codebooks."""
    rng = random.Random(SEED)
    jobs = []
    for leader, rows in _census().items():
        for r in rng.sample(sorted(rows, key=lambda r: r["slug"]), PER_LEADER):
            jobs += [(f"{leader}|{r['slug']}", book, _mask(leader, text=r["text"])) for book in CODEBOOKS]
    HV_VARIANTS["neutral"] = NEUTRAL
    _code(OUT / "referee_masked.jsonl", jobs=jobs)


def footer() -> None:
    """Code FOOTER_N seeded Orbán pages that carry the headline footer, with the footer cut, strict and broad."""
    rows = [r for r in _census()["Orbán"] if FOOTER.search(r["text"])]
    print(f"Orbán pages with the footer: {len(rows)} of {len(_census()['Orbán'])}")
    pick = random.Random(SEED).sample(sorted(rows, key=lambda r: r["slug"]), FOOTER_N)
    jobs = [(r["slug"], book, FOOTER.split(r["text"], maxsplit=1)[0]) for r in pick for book in ("strict", "broad")]
    _code(OUT / "referee_footer.jsonl", jobs=jobs)


def _kappa(a: list[int], *, b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score() -> None:
    """Print census against masked and neutral shares per leader, and the footer recode's flips."""
    census = {f"{ld}|{r['slug']}": r for ld, rows in _census().items() for r in rows}
    lab: dict[str, dict[str, int]] = {}
    for r in _rows("referee_masked"):
        lab.setdefault(r["codebook"], {})[r["slug"]] = r["hv"]
    for book, ref in (("strict", "strict"), ("broad", "broad"), ("neutral", "strict")):
        a, b = [], []
        for leader in CENSUS:
            keys = sorted(k for k in lab[book] if k.startswith(f"{leader}|"))
            x, y = [census[k][ref] for k in keys], [lab[book][k] for k in keys]
            a += x
            b += y
            print(f"{book} masked vs census {ref}, {leader}: {sum(x)}/{len(x)} census, {sum(y)}/{len(y)} masked, "
                  f"{sum(p != q for p, q in zip(x, y, strict=True))} flips")  # fmt: skip
        print(f"{book} masked vs census {ref}, all: kappa {_kappa(a, b=b):.2f} on {len(a)}")
    foot = {(r["slug"], r["codebook"]): r["hv"] for r in _rows("referee_footer")}
    orban = {r["slug"]: r for r in _census()["Orbán"]}
    for book in ("strict", "broad"):
        keys = sorted(s for s, b in foot if b == book)
        x, y = [orban[s][book] for s in keys], [foot[(s, book)] for s in keys]
        print(f"footer cut, {book}: {sum(x)}/{len(x)} with footer, {sum(y)}/{len(y)} without, "
              f"{sum(p and not q for p, q in zip(x, y, strict=True))} lost, "
              f"{sum(q and not p for p, q in zip(x, y, strict=True))} gained")  # fmt: skip


def aligned() -> None:
    """Print 2019-20 shares per leader and odds ratios against Orbán with log length, quarter-cluster bootstrap."""
    rng = np.random.default_rng(SEED)
    census = _census()
    win = {ld: [r for r in rows if r["date"][:4] in ("2019", "2020")] for ld, rows in census.items()}
    for book in ("strict", "broad"):
        for leader, rows in win.items():
            k, n = sum(r[book] for r in rows), len(rows)
            lo, hi = _wilson(k, n=n)
            print(f"2019-20 {book} {leader}: {k}/{n} = {k / n:.2f} ({lo:.2f}-{hi:.2f})")
        for leader in list(CENSUS)[1:]:
            rows = win["Orbán"] + win[leader]
            k = sum(r[book] for r in win[leader])
            if k < 10:
                print(f"2019-20 {book} {leader} against Orbán: {k} positives, too few for an odds ratio")
                continue
            q = np.array([f"{r['date'][:4]}Q{(int(r['date'][5:7]) - 1) // 3 + 1}" for r in rows])
            x = np.column_stack([np.ones(len(rows)), [r in win[leader] for r in rows],
                                 [math.log(r["chars"]) for r in rows]]).astype(float)  # fmt: skip
            y = np.array([r[book] for r in rows], float)
            b, _ = _logit(x, y=y)
            quarters = np.unique(q)
            draws = []
            for _ in range(BOOT):
                idx = np.concatenate([np.flatnonzero(q == c) for c in rng.choice(quarters, len(quarters))])
                if 0 < y[idx].sum() < len(idx) and x[idx, 1].min() < x[idx, 1].max():
                    draws.append(_logit(x[idx], y=y[idx])[0][1])
            lo, hi = np.percentile(draws, [2.5, 97.5])
            print(f"2019-20 {book} {leader} against Orbán, length held fixed: odds ratio {math.exp(b[1]):.2f} "
                  f"(quarter-cluster 95% {math.exp(lo):.2f}-{math.exp(hi):.2f}, {len(quarters)} quarters)")  # fmt: skip


def terms() -> None:
    """Print Trump's strict and broad shares by term, since the census samples 2025 far above its share of speeches."""
    rows = _census()["Trump"]
    for book in ("strict", "broad"):
        for label, keep in (("first term", lambda d: d < "2022"), ("2025", lambda d: d >= "2025")):
            sel = [r for r in rows if keep(r["date"])]
            k, n = sum(r[book] for r in sel), len(sel)
            lo, hi = _wilson(k, n=n)
            print(f"Trump {book}, {label}: {k}/{n} = {k / n:.2f} ({lo:.2f}-{hi:.2f})")


if __name__ == "__main__":
    {"masked": masked, "footer": footer, "score": score, "aligned": aligned, "terms": terms}[sys.argv[1]]()
