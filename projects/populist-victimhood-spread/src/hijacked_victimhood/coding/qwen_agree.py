"""Cross-family agreement under the rule frozen in probe.md: a seeded sample of already Claude-coded speeches per
leader, recoded by the local Qwen model under the strict and broad codebooks, with Cohen's kappa per codebook.
Arguments: sample | code [CAP] | score; code resumes, and CAP bounds new labels per run"""

import json
import random
import sys
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from hijacked_victimhood.coding.code_llm import HV_VARIANTS, QWEN, SPEECH_FRAME, _kappa

SEED, PER_LEADER, LINE = 20261123, 20, 0.6
# leader: (sample files, strict label files, broad label files)
SOURCES = {
    "Orbán": (("pilot_sample", "held_sample"), ("pilot_strict_claude", "held_strict_claude"), ("orban_broad_claude",)),
    "Trump": (
        ("trump_sample", "trump_held_sample"),
        ("trump_strict_claude", "trump_held_strict_claude"),
        ("trump_broad_claude",),
    ),
    "Erdoğan": (("erdogan_sample",), ("erdogan_strict_claude",), ("erdogan_broad_claude",)),
    "Putin": (("putin_sample",), ("putin_strict_claude",), ("putin_broad_claude",)),
}
SAMPLE, OUT = Path("out/qwen_agree_sample.jsonl"), Path("out/qwen_agree_labels.jsonl")


def _load(names: tuple[str, ...]) -> list[dict]:
    return [json.loads(line) for n in names for line in Path(f"out/{n}.jsonl").read_text().splitlines()]


def sample() -> None:
    """Draw the seeded per-leader sample from speeches Claude coded under both codebooks."""
    rng, picked = random.Random(SEED), []
    for leader, (texts, strict, broad) in SOURCES.items():
        both = {j["slug"] for j in _load(strict)} & {j["slug"] for j in _load(broad)}
        pool = sorted((r for r in _load(texts) if r["slug"] in both), key=lambda r: r["slug"])
        picked += [{"leader": leader, "slug": r["slug"], "text": r["text"]} for r in rng.sample(pool, PER_LEADER)]
    SAMPLE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked))
    print(f"✅ {len(picked)} speeches", file=sys.stderr)


def code() -> None:
    """Code the sample with Qwen under both codebooks, resuming from earlier labels."""
    done = {(j["slug"], j["variant"]) for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    todo = [(r, v) for r in map(json.loads, SAMPLE.read_text().splitlines()) for v in HV_VARIANTS
            if (r["slug"], v) not in done]  # fmt: skip
    todo = todo[: int(sys.argv[2])] if len(sys.argv) > 2 else todo
    model, tok, *_ = load(str(QWEN))
    sampler = make_sampler(temp=0.0)
    with OUT.open("a") as f:
        for r, v in todo:
            system = (
                SPEECH_FRAME + HV_VARIANTS[v] + f" The leader is {r['leader']}. "
                'Reply with JSON only: {"sv": 1 if any passage is SV else 0, "hv": 1 if any passage is HV else 0}.'
            )
            msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"<speech>\n{r['text']}\n</speech>"},
            ]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
            reply = generate(model, tok, prompt=prompt, max_tokens=60, sampler=sampler).strip()
            try:
                hv = json.loads(reply)["hv"]
            except (json.JSONDecodeError, KeyError, TypeError) as err:
                raise ValueError(f"{r['slug']}: reply outside the schema: {reply[:80]!r}") from err
            if hv not in (0, 1):
                raise ValueError(f"{r['slug']}: hv outside 0/1: {hv!r}")
            f.write(json.dumps({"slug": r["slug"], "leader": r["leader"], "variant": v, "hv": hv}) + "\n")
            f.flush()
    print(f"✅ {len(done) + len(todo)} labels of {2 * len(SAMPLE.read_text().splitlines())}", file=sys.stderr)


def score() -> None:
    """Print kappa between Claude and Qwen per codebook, pooled and per leader."""
    qwen = {(j["slug"], j["variant"]): j["hv"] for j in map(json.loads, OUT.read_text().splitlines())}
    for v, col in (("strict", 1), ("broad", 2)):
        pairs: dict[str, list[tuple[int, int]]] = {}
        for leader, files in SOURCES.items():
            claude = {j["slug"]: j["hv"] for j in _load(files[col])}
            pairs[leader] = [(claude[s], h) for (s, var), h in qwen.items() if var == v and s in claude]
        flat = [p for ps in pairs.values() for p in ps]
        a, b = [x for x, _ in flat], [y for _, y in flat]
        k = _kappa(a, b=b)
        print(f"{v}: n {len(flat)}, Claude HV {sum(a)}, Qwen HV {sum(b)}, kappa {k:.2f} (line {LINE}: {k >= LINE})")
        for leader, ps in pairs.items():
            agree = sum(x == y for x, y in ps)
            print(
                f"  {leader}: agree {agree}/{len(ps)}, Claude HV {sum(x for x, _ in ps)}, Qwen {sum(y for _, y in ps)}"
            )


if __name__ == "__main__":
    {"sample": sample, "code": code, "score": score}[sys.argv[1]]()
