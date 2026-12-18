"""Lumen Freight's customer policies as code (source: data/policies/*.md).

These rules decide what the agent is *allowed* to do. They live here, not in the prompt: a model
can be talked out of a prompt instruction, but not out of an `if` statement.
"""

from datetime import date, timedelta

import numpy as np

CLAIM_WINDOW_DAYS = 7  # Damaged and Lost Shipment Claims > Reporting Damage
LOST_AFTER_BUSINESS_DAYS = 10  # > Lost Shipments
LIABILITY_PER_LB = 2.50  # > Liability Limits
LIABILITY_CAP = 100.0
DECLARED_VALUE_CAP = 50_000.0
GUARANTEE_REQUEST_DAYS = 15  # Delivery Service Levels > Money-Back Guarantee
REFUND_APPROVAL_THRESHOLD = 100.0  # internal: larger refunds need a human
RESCHEDULE_HORIZON_DAYS = 7  # Delivery Attempts: held at the depot for 7 days


class PolicyError(Exception):
    """An action the policy does not allow. The message is shown to the agent."""


def business_days_between(start: date, end: date) -> int:
    return int(np.busday_count(start, end))


def max_payable(weight_lb: float, declared_value: float | None) -> float:
    if declared_value:
        return min(declared_value, DECLARED_VALUE_CAP)
    return min(round(weight_lb * LIABILITY_PER_LB, 2), LIABILITY_CAP)


def check_damage_claim(status: str, delivered_on: date | None, today: date) -> None:
    if status != "delivered" or delivered_on is None:
        raise PolicyError("Damage claims can only be filed for delivered shipments.")
    if (today - delivered_on).days > CLAIM_WINDOW_DAYS:
        raise PolicyError(
            f"Damage must be reported within {CLAIM_WINDOW_DAYS} days of delivery; this shipment "
            f"was delivered on {delivered_on.isoformat()}."
        )


def check_lost_claim(status: str, last_update: date, today: date) -> None:
    if status == "delivered":
        raise PolicyError("The shipment was delivered, so it cannot be claimed as lost.")
    idle = business_days_between(last_update, today)
    if idle < LOST_AFTER_BUSINESS_DAYS:
        raise PolicyError(
            f"A shipment counts as lost after {LOST_AFTER_BUSINESS_DAYS} business days without a "
            f"tracking update; the last update was {idle} business days ago."
        )


def guarantee_refund_amount(
    service: str,
    price: float,
    scheduled: date,
    delivered_on: date | None,
    delay_reason: str | None,
    today: date,
) -> float:
    """Money-back guarantee: full shipping charge for a late Express shipment, if Lumen Freight
    caused the delay and the request is made within 15 days of the scheduled date."""
    if service != "express":
        raise PolicyError("The money-back guarantee only covers Express shipments.")
    late = (delivered_on or today) > scheduled
    if not late:
        raise PolicyError("The shipment was not late, so the guarantee does not apply.")
    if delay_reason != "carrier":
        raise PolicyError(
            f"The delay was caused by {delay_reason or 'an unknown reason'}; the guarantee only "
            "covers delays caused by Lumen Freight."
        )
    if (today - scheduled).days > GUARANTEE_REQUEST_DAYS:
        raise PolicyError(
            f"Guarantee refunds must be requested within {GUARANTEE_REQUEST_DAYS} days of the "
            f"scheduled delivery date ({scheduled.isoformat()})."
        )
    return price


def check_reschedule(status: str, new_date: date, today: date) -> None:
    if status not in ("in_transit", "out_for_delivery"):
        raise PolicyError(f"A shipment that is '{status}' cannot be rescheduled.")
    if new_date <= today:
        raise PolicyError("The new delivery date must be in the future.")
    if new_date > today + timedelta(days=RESCHEDULE_HORIZON_DAYS):
        raise PolicyError(
            f"Deliveries can be rescheduled up to {RESCHEDULE_HORIZON_DAYS} days ahead."
        )
    if new_date.weekday() >= 5:
        raise PolicyError("Rescheduled deliveries must be on a weekday (Monday to Friday).")
