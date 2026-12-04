"""Guard the spend ledger: worst-case pricing, the cap refusal, restarts and price coverage."""

from pathlib import Path

from token_tax.budget import Ledger, Request, worst_case_usd
from token_tax.config import Price, models, prices

RATE = Price(
    input=2.0,
    output=10.0,
    cache_write=None,
    cache_read=None,
    batch_multiplier=0.5,
    context_window=1_000_000,
    priced_on="x",
    promotional=False,
)


def test_worst_case_uses_full_output_limit_at_batch_rate() -> None:
    cost = worst_case_usd(
        requests=[Request(model="m", input_tokens=1_000)], prices={"m": RATE}, max_output_tokens=8_000
    )
    assert cost == (1_000 * 2.0 + 8_000 * 10.0) * 0.5 / 1_000_000


def test_ledger_refuses_a_reservation_over_the_cap(tmp_path: Path) -> None:
    ledger = Ledger.open(path=tmp_path / "ledger.json", cap_usd=20.0)
    assert ledger.reserve(amount=15.0)
    assert not ledger.reserve(amount=6.0)
    ledger.settle(reserved=15.0, billed=4.0)
    assert ledger.reserve(amount=6.0)


def test_ledger_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    Ledger.open(path=path, cap_usd=20.0).reserve(amount=7.5)
    assert Ledger.open(path=path, cap_usd=20.0).remaining() == 12.5


def test_every_generation_model_has_a_price() -> None:
    priced = prices()
    missing = [m.key for m in models() if m.generation and m.key not in priced]
    assert not missing
