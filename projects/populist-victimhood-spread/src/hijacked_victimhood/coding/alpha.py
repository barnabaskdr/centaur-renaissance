"""Krippendorff's alpha (nominal, two coders, every unit coded by both) beside Cohen's kappa for the logged coder
pairs: Claude and Qwen on the 80 speeches under each codebook, and each model against Voit et al.'s coders.
Arguments: , after qwen_agree.py score and code_llm.py score have run; prints to stdout"""

import json

from hijacked_victimhood.coding.code_llm import OUT, SAMPLE, _done, _kappa
from hijacked_victimhood.coding.qwen_agree import OUT as QWEN_LABELS
from hijacked_victimhood.coding.qwen_agree import SOURCES, _load


def _alpha(a: list[int], *, b: list[int]) -> float:
    vals = a + b
    n, n1 = len(vals), sum(vals)
    off = sum(x != y for x, y in zip(a, b, strict=True))
    return 1 - (n - 1) * off / (n1 * (n - n1))


def _print(name: str, *, a: list[int], b: list[int]) -> None:
    print(f"{name}: n {len(a)}, alpha {_alpha(a, b=b):.3f}, kappa {_kappa(a, b=b):.3f}")


def main() -> None:
    """Print Krippendorff's alpha and Cohen's kappa for each logged coder pair."""
    qwen = {(j["slug"], j["variant"]): j["hv"] for j in map(json.loads, QWEN_LABELS.read_text().splitlines())}
    for v, col in (("strict", 1), ("broad", 2)):
        flat = []
        for files in SOURCES.values():
            claude = {j["slug"]: j["hv"] for j in _load(files[col])}
            flat += [(claude[s], h) for (s, var), h in qwen.items() if var == v and s in claude]
        _print(f"speeches {v}, Claude vs Qwen", a=[x for x, _ in flat], b=[y for _, y in flat])
    human = {j["row"]: j["human"] for j in map(json.loads, SAMPLE.read_text().splitlines())}
    rows = sorted(human)
    for variant in ("voit", "strict"):
        for m in ("claude", "qwen"):
            lab = _done(OUT / f"voit_{variant}_{m}.jsonl")
            _print(
                f"manifestos {variant} definition, {m} vs Voit coders",
                a=[human[r] for r in rows],
                b=[lab[r] for r in rows],
            )


if __name__ == "__main__":
    main()
