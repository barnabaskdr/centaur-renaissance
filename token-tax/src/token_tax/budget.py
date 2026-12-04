"""The spend cap for the paid output-side run, enforced before a request is sent, never after it is billed.

Batch jobs bill asynchronously, so a running total cannot stop spend already submitted. Each wave therefore reserves
its worst case (counted input plus the full output limit, at the batch rate) and runs only if that fits what is left.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from token_tax.config import Price
from token_tax.store import write_atomic


@dataclass(frozen=True, slots=True)
class Request:
    model: str
    input_tokens: int


def worst_case_usd(requests: list[Request], *, prices: dict[str, Price], max_output_tokens: int) -> float:
    """Return the most a set of requests can cost if every answer runs to the output limit."""
    total = 0.0
    for request in requests:
        rate = prices[request.model]
        per_token = request.input_tokens * rate.input + max_output_tokens * rate.output
        total += per_token * rate.batch_multiplier / 1_000_000
    return total


@dataclass(slots=True)
class Ledger:
    """Spend settled from billed usage plus worst-case reservations still outstanding, persisted after every change."""

    path: Path
    cap_usd: float
    settled_usd: float = 0.0
    reserved_usd: float = 0.0

    @classmethod
    def open(cls, path: Path, *, cap_usd: float) -> "Ledger":
        """Load the ledger from disk, or start an empty one."""
        if not path.exists():
            return cls(path=path, cap_usd=cap_usd)
        state = json.loads(path.read_text(encoding="utf-8"))
        return cls(path=path, cap_usd=cap_usd, settled_usd=state["settled_usd"], reserved_usd=state["reserved_usd"])

    def remaining(self) -> float:
        """Return what can still be reserved."""
        return self.cap_usd - self.settled_usd - self.reserved_usd

    def reserve(self, amount: float) -> bool:
        """Reserve a worst case if it fits, and say whether it did."""
        if amount > self.remaining():
            return False
        self.reserved_usd += amount
        self._save()
        return True

    def settle(self, reserved: float, *, billed: float) -> None:
        """Release a reservation and record what was actually billed."""
        self.reserved_usd -= reserved
        self.settled_usd += billed
        self._save()

    def _save(self) -> None:
        state = {"cap_usd": self.cap_usd, "settled_usd": self.settled_usd, "reserved_usd": self.reserved_usd}
        write_atomic(path=self.path, data=(json.dumps(state, indent=2) + "\n").encode("utf-8"))
