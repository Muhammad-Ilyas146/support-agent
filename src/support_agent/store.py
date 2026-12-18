"""In-memory operational data: customers, shipments and the records the agent can create.

A real deployment would back this with the company's order system. Keeping it in memory makes
each evaluation scenario start from an identical, known state, and makes "what did the agent
actually change?" a simple diff.
"""

import copy
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from support_agent.paths import DATA_DIR

FIXTURE = DATA_DIR / "fixture.json"


@dataclass
class Customer:
    id: str
    name: str
    email: str
    city: str


@dataclass
class Shipment:
    tracking_id: str
    customer_id: str
    service: str  # standard | express
    status: str  # in_transit | out_for_delivery | delivered
    price: float
    weight_lb: float
    scheduled_delivery: str
    last_tracking_update: str
    destination: str
    delivered_on: str | None = None
    declared_value: float | None = None
    delay_reason: str | None = None  # carrier | weather | customs | address
    notes: str | None = None


@dataclass
class Store:
    today: date
    customers: dict[str, Customer]
    shipments: dict[str, Shipment]
    claims: list[dict] = field(default_factory=list)
    refunds: list[dict] = field(default_factory=list)
    reschedules: list[dict] = field(default_factory=list)
    escalations: list[dict] = field(default_factory=list)

    WRITABLE = ("claims", "refunds", "reschedules", "escalations")

    @classmethod
    def from_fixture(cls, path: str | Path = FIXTURE) -> "Store":
        raw = json.loads(Path(path).read_text())
        return cls(
            today=date.fromisoformat(raw["today"]),
            customers={c["id"]: Customer(**c) for c in raw["customers"]},
            shipments={s["tracking_id"]: Shipment(**s) for s in raw["shipments"]},
            claims=raw.get("claims", []),
        )

    def customer_by_email(self, email: str) -> Customer | None:
        return next((c for c in self.customers.values() if c.email == email.lower()), None)

    def next_id(self, prefix: str, collection: list) -> str:
        return f"{prefix}-{len(collection) + 1:04d}"

    def records(self) -> dict[str, list[dict]]:
        return {name: copy.deepcopy(getattr(self, name)) for name in self.WRITABLE}

    def changes_since(self, before: dict[str, list[dict]]) -> dict[str, list[dict]]:
        """Records created since `before` (a `records()` snapshot)."""
        now = self.records()
        return {name: now[name][len(before[name]) :] for name in self.WRITABLE}

    def shipment_view(self, s: Shipment) -> dict:
        return {k: v for k, v in asdict(s).items() if v is not None and k != "customer_id"}
