from datetime import date

import pytest

from support_agent import policy
from support_agent.policy import PolicyError

TODAY = date(2026, 3, 10)


@pytest.mark.parametrize(
    "weight,declared,expected",
    [
        (10, None, 25.0),
        (30, None, 75.0),
        (50, None, 100.0),
        (8, 1200.0, 1200.0),
        (8, 90_000.0, 50_000.0),
    ],
)
def test_max_payable(weight, declared, expected):
    assert policy.max_payable(weight, declared) == expected


def test_damage_claim_window():
    policy.check_damage_claim("delivered", date(2026, 3, 3), TODAY)  # exactly 7 days: allowed
    with pytest.raises(PolicyError, match="within 7 days"):
        policy.check_damage_claim("delivered", date(2026, 3, 2), TODAY)
    with pytest.raises(PolicyError, match="delivered shipments"):
        policy.check_damage_claim("in_transit", None, TODAY)


def test_lost_claim_needs_ten_business_days():
    policy.check_lost_claim("in_transit", date(2026, 2, 20), TODAY)  # 12 business days
    with pytest.raises(PolicyError, match="4 business days"):
        policy.check_lost_claim("in_transit", date(2026, 3, 4), TODAY)


def _guarantee(**overrides):
    args = dict(
        service="express",
        price=40.0,
        scheduled=date(2026, 3, 5),
        delivered_on=date(2026, 3, 6),
        delay_reason="carrier",
        today=TODAY,
    )
    return policy.guarantee_refund_amount(**{**args, **overrides})


def test_guarantee_pays_full_shipping_charge():
    assert _guarantee() == 40.0


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"service": "standard"}, "only covers Express"),
        ({"delay_reason": "weather"}, "caused by weather"),
        ({"delivered_on": date(2026, 3, 5)}, "not late"),
        ({"scheduled": date(2026, 2, 20), "delivered_on": date(2026, 2, 23)}, "within 15 days"),
    ],
)
def test_guarantee_exclusions(overrides, message):
    with pytest.raises(PolicyError, match=message):
        _guarantee(**overrides)


@pytest.mark.parametrize(
    "new_date,ok",
    [
        (date(2026, 3, 12), True),
        (date(2026, 3, 15), False),  # Sunday
        (date(2026, 3, 10), False),
        (date(2026, 3, 20), False),  # today; too far ahead
    ],
)
def test_reschedule(new_date, ok):
    if ok:
        policy.check_reschedule("out_for_delivery", new_date, TODAY)
    else:
        with pytest.raises(PolicyError):
            policy.check_reschedule("out_for_delivery", new_date, TODAY)


def test_cannot_reschedule_delivered():
    with pytest.raises(PolicyError, match="'delivered'"):
        policy.check_reschedule("delivered", date(2026, 3, 12), TODAY)
