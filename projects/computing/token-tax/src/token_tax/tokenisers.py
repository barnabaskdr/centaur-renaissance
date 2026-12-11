"""Open tokenisers from Hugging Face at a recorded revision, with the harness checks every one passes before use."""

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from token_tax.config import Model

# Tokeniser files only. `*.py` covers the remote-code tokenisers and `config.json` lets AutoTokenizer pick a class.
ALLOW = [
    "tokenizer*",
    "*.model",
    "*.tiktoken",
    "vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "config.json",
    "*.py",
]
# Round-trip probes in scripts the EU languages and comparators use, none of it corpus text.
PROBES = [
    "Hello, world.",
    "Árvíztűrő tükörfúrógép.",
    "Ħarġa ta' Ġunju.",
    "Ελληνικά.",
    "Гражданство.",
    "中文。",
    "한국어.",
]
BATCH = 256


def load(model: Model) -> tuple[str, PreTrainedTokenizerBase]:
    """Download one tokeniser at its current revision and return (revision SHA, tokeniser)."""
    if model.hf_repo is None:
        raise ValueError(f"{model.key} has no hf_repo")
    revision = HfApi().model_info(model.hf_repo).sha
    if revision is None:
        raise ValueError(f"{model.hf_repo} reports no revision")
    if model.trust_remote_code not in (None, revision):
        raise ValueError(f"{model.hf_repo} moved to {revision}; read its tokeniser code, then pin it in params.yaml")
    path = snapshot_download(repo_id=model.hf_repo, revision=revision, allow_patterns=ALLOW)
    tokeniser = AutoTokenizer.from_pretrained(path, trust_remote_code=model.trust_remote_code is not None)
    if not isinstance(tokeniser, PreTrainedTokenizerBase):
        raise TypeError(f"{model.hf_repo} loaded no tokeniser")
    return revision, tokeniser


def harness(key: str, *, tokeniser: PreTrainedTokenizerBase) -> list[str]:
    """Fail on empty-text tokens or batch counts that differ from single ones, and return probes that do not round-trip."""
    empty = tokeniser.encode("", add_special_tokens=False)
    if empty:
        raise ValueError(f"{key} encodes empty text as {len(empty)} tokens")
    single = [len(tokeniser.encode(probe, add_special_tokens=False)) for probe in PROBES]
    if counts(tokeniser=tokeniser, texts=PROBES) != single:
        raise ValueError(f"{key} counts differently in batches than one text at a time")
    return [
        probe
        for probe in PROBES
        if tokeniser.decode(tokeniser.encode(probe, add_special_tokens=False), clean_up_tokenization_spaces=False)
        != probe
    ]


def counts(tokeniser: PreTrainedTokenizerBase, texts: list[str]) -> list[int]:
    """Return the token count of each text, encoded in batches without special tokens."""
    out: list[int] = []
    for start in range(0, len(texts), BATCH):
        encoded = tokeniser(texts[start : start + BATCH], add_special_tokens=False)["input_ids"]
        out += [len(ids) for ids in encoded]
    return out
