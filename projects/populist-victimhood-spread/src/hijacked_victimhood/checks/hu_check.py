"""Translation check under the rule frozen in probe.md: the borrowing test on Orbán's Hungarian originals, with
the English lexicon translated, and a sign test on date-matched Kossuth radio interviews of whether the English
translation carries fewer US-movement terms than the original. Arguments: none"""

import json
import math
import re
from pathlib import Path

from hijacked_victimhood.census.orban_pilot import CPAC_HU, FIRST, LAST, MIN_CHARS, US_FRAMES, _ratio_ci

# the frozen English list, term by term: weaponise, deep state, woke, cancel culture, MAGA, make America great,
# drain the swamp (either order, up to three words apart), CPAC
HU_FRAMES = (
    r"fegyverként (?:használ|vet)|mélyállam|\bwoke|\bvók|eltörlés[- ]?kultúr|cancel culture|\bMAGA\b"
    r"|make america great|Amerikát (?:ismét|újra) naggyá|drain the swamp"
    r"|lecsapol\w*\W+(?:\w+\W+){0,3}mocs[aá]r|mocs[aá]r\w*\W+(?:\w+\W+){0,3}lecsapol|\bCPAC\b"
)


def _rows(path: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return [r for r in rows if FIRST <= r["date"] <= LAST and r["chars"] >= MIN_CHARS]


def _hits(text: str, *, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.I))


def _sign_p(k: int, *, n: int) -> float:
    # two-sided exact binomial at one half
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> None:
    """Print the Hungarian borrowing ratio and the matched-pair translation sign test."""
    hu, en = _rows("out/hu_frame.jsonl"), _rows("out/frame.jsonl")
    pre = [r for r in hu if r["date"] < CPAC_HU]
    post = [r for r in hu if r["date"] >= CPAC_HU]
    print(f"Hungarian frame: {len(hu)} pages in window ({len(pre)} before CPAC Hungary, {len(post)} after)")
    a = sum(_hits(r["text"], pattern=HU_FRAMES) for r in post)
    b = sum(_hits(r["text"], pattern=HU_FRAMES) for r in pre)
    words = [sum(len(r["text"].split()) for r in g) for g in (post, pre)]
    r, lo, hi = _ratio_ci(a, na=words[0], b=b, nb=words[1])
    print(f"US frames per word in Hungarian, post/pre: {r:.2f} (95% {lo:.2f}-{hi:.2f}); hits {b} before, {a} after")
    print(f"borrowing visible in the originals (interval above 1): {lo > 1}")
    by_date = {}
    for side, rows in (("hu", hu), ("en", en)):
        for row in rows:
            if "kossuth" in row["slug"]:
                by_date.setdefault(row["date"], {}).setdefault(side, []).append(row)
    pairs = [(d["hu"][0], d["en"][0]) for d in by_date.values() if len(d.get("hu", [])) == 1 == len(d.get("en", []))]
    diffs = [_hits(h["text"], pattern=HU_FRAMES) - _hits(e["text"], pattern=US_FRAMES) for h, e in pairs]
    more, fewer = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
    p = _sign_p(k=more, n=more + fewer) if more + fewer else 1.0
    tot = (
        sum(_hits(h["text"], pattern=HU_FRAMES) for h, _ in pairs),
        sum(_hits(e["text"], pattern=US_FRAMES) for _, e in pairs),
    )
    print(f"matched Kossuth interviews: {len(pairs)}; hits Hungarian {tot[0]}, English {tot[1]}; "
          f"pairs with more in Hungarian {more}, fewer {fewer}, sign test p {p:.3f}")  # fmt: skip
    print(f"translation hides terms (more in Hungarian, p < 0.05): {more > fewer and p < 0.05}")


if __name__ == "__main__":
    main()
