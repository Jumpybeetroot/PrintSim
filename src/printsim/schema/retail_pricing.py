"""Offline retail price observations used for PrintSim budgeting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files


@dataclass(frozen=True)
class RetailPrice:
    vendor: str
    url: str
    checked_on: str
    product: str
    listing_price_usd: float
    listing_quantity: float = 1
    complete: bool = True
    includes_motor: bool = False
    notes: str = ""

    @property
    def unit_cost_usd(self) -> float:
        return self.listing_price_usd / self.listing_quantity


@lru_cache(maxsize=1)
def retail_price_catalog() -> dict[str, RetailPrice]:
    """Load the packaged USD price snapshot on the first cost calculation."""
    path = files("printsim.schema").joinpath("retail_prices.json")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {key: RetailPrice(**record) for key, record in rows.items()}
