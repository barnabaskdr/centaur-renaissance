"""Typed views of `params.yaml` and `data/prices.yaml`, the only places a language, model or price is declared.

Every step filters these tables rather than keeping its own list, so adding a language or model is a config edit.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

ROOT = Path(__file__).resolve().parents[2]

Access = Literal["open", "closed"]
Route = Literal["vendor_batch", "openrouter", "none"]
Vendor = Literal["anthropic", "openai", "google"]


@dataclass(frozen=True, slots=True)
class Language:
    iso: str
    iso3: str
    name: str
    ntrex_code: str
    dgt_code: str | None
    eu: bool
    sources: tuple[str, ...]
    whitespace_words: bool
    output_tasks: bool


@dataclass(frozen=True, slots=True)
class Model:
    key: str
    access: Access
    hf_repo: str | None
    trust_remote_code: str | None  # the reviewed revision whose remote code may run
    vendor: Vendor | None
    api_id: str | None
    route: Route
    generation: bool
    validation_only: bool
    effort: str | None


@dataclass(frozen=True, slots=True)
class Price:
    input: float
    output: float
    cache_write: float | None
    cache_read: float | None
    batch_multiplier: float
    context_window: int
    priced_on: str
    promotional: bool


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def params() -> dict:
    """Return the parsed `params.yaml`."""
    return _load(name="params.yaml")


def languages() -> list[Language]:
    """Return every declared language in file order."""
    return [
        Language(
            iso=row["iso"],
            iso3=row["iso3"],
            name=row["name"],
            ntrex_code=row["ntrex_code"],
            dgt_code=row.get("dgt_code"),
            eu=row["eu"],
            sources=tuple(row["sources"]),
            whitespace_words=row["whitespace_words"],
            output_tasks=row["output_tasks"],
        )
        for row in params()["languages"]
    ]


def models() -> list[Model]:
    """Return every declared model in file order."""
    return [
        Model(
            key=key,
            access=row["access"],
            hf_repo=row.get("hf_repo"),
            trust_remote_code=row.get("trust_remote_code"),
            vendor=row.get("vendor"),
            api_id=row.get("api_id"),
            route=row["route"],
            generation=row["generation"],
            validation_only=row.get("validation_only", False),
            effort=row["effort"] if row["generation"] else None,
        )
        for key, row in params()["models"].items()
    ]


def prices() -> dict[str, Price]:
    """Return the dated rates per model key, with no neighbour's rate standing in for a missing one."""
    return {
        key: Price(
            input=row["input"],
            output=row["output"],
            cache_write=row.get("cache_write"),
            cache_read=row.get("cache_read"),
            batch_multiplier=row["batch_multiplier"],
            context_window=row["context_window"],
            priced_on=row["priced_on"],
            promotional=row["promotional"],
        )
        for key, row in _load(name="data/prices.yaml")["rates"].items()
    }
