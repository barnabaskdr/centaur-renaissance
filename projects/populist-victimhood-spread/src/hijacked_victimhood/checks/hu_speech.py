"""Speech-level borrowing and translation-selection test under the rule frozen in probe.md, on the Hungarian
originals: the share of speeches using any US-movement term except the venue name CPAC, after against before CPAC
Hungary, and whether abouthungary translated term-bearing speeches less often. Arguments: none"""

import math
import re

from hijacked_victimhood.census.orban_pilot import CPAC_HU
from hijacked_victimhood.checks.hu_check import HU_FRAMES, _rows

# frozen lexicon with MAGA matched in capitals only (Hungarian "maga") and the venue name dropped
TERMS = HU_FRAMES.replace(r"\bMAGA\b", r"(?-i:\bMAGA\b)").replace(r"|\bCPAC\b", "")


def _rr(a: float, *, na: float, b: float, nb: float) -> tuple[float, float, float]:
    # risk ratio with the log-scale Wald interval; a 0.5 add keeps empty cells finite
    a, b, na, nb = a + 0.5, b + 0.5, na + 0.5, nb + 0.5
    r, se = (a / na) / (b / nb), math.sqrt(1 / a - 1 / na + 1 / b - 1 / nb)
    return r, r * math.exp(-1.96 * se), r * math.exp(1.96 * se)


def main() -> None:
    """Print the speech-level borrowing ratio and the translation-selection ratio."""
    if not ("CPAC" not in TERMS and re.findall(TERMS, "maga a MAGA", flags=re.I) == ["MAGA"]):
        raise ValueError(
            "failed check: 'CPAC' not in TERMS and re.findall(TERMS, 'maga a MAGA', flags=re.I) == ['MAGA']"
        )
    hu, en_dates = _rows("out/hu_frame.jsonl"), {r["date"] for r in _rows("out/frame.jsonl")}
    has = {r["slug"]: bool(re.search(TERMS, r["text"], flags=re.I)) for r in hu}
    pre = [r for r in hu if r["date"] < CPAC_HU]
    post = [r for r in hu if r["date"] >= CPAC_HU]
    a, b = sum(has[r["slug"]] for r in post), sum(has[r["slug"]] for r in pre)
    r, lo, hi = _rr(a, na=len(post), b=b, nb=len(pre))
    print(f"speeches with a US term: {b}/{len(pre)} before CPAC Hungary, {a}/{len(post)} after")
    print(f"share ratio post/pre {r:.2f} (95% {lo:.2f}-{hi:.2f}); borrowing at speech level (above 1): {lo > 1}")
    tr = [r for r in post if r["date"] in en_dates]
    yes, no = [r for r in post if has[r["slug"]]], [r for r in post if not has[r["slug"]]]
    ty, tn = sum(r["date"] in en_dates for r in yes), sum(r["date"] in en_dates for r in no)
    r, lo, hi = _rr(ty, na=len(yes), b=tn, nb=len(no))
    print(f"after CPAC Hungary, {len(tr)}/{len(post)} Hungarian speeches have an English page that day; "
          f"with a US term {ty}/{len(yes)}, without {tn}/{len(no)}")  # fmt: skip
    print(f"translation ratio {r:.2f} (95% {lo:.2f}-{hi:.2f}); term speeches translated less (below 1): {hi < 1}")


if __name__ == "__main__":
    main()
