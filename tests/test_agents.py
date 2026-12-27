from contextlib import closing

import pytest
from conftest import ask

from refund_desk import shop
from refund_desk.agents import order_agent, policy_agent
from refund_desk.llm import ModelError


@pytest.mark.parametrize(
    "order_id, reason, refunded, allowed",
    [
        ("1042", "damaged", False, True),
        ("1042", "damaged", True, False),
        ("1042", "changed_mind", False, True),
        ("1042", "not_received", False, False),
        ("1043", "damaged", False, False),
        ("1044", "changed_mind", False, False),
        ("1044", "damaged", False, True),
        ("1045", "not_received", False, True),
        ("1045", "damaged", False, False),
        ("1042", "nonsense", False, False),
    ],
)
def test_check_policy(order_id, reason, refunded, allowed):
    decision = shop.check_policy(shop.find_order(order_id), reason, refunded)
    assert decision["allowed"] is allowed
    assert decision["explanation"]


@pytest.mark.parametrize(
    "reason, days, allowed",
    [
        ("damaged", 30, True),
        ("damaged", 31, False),
        ("changed_mind", 14, True),
        ("changed_mind", 15, False),
    ],
)
def test_policy_day_limits(reason, days, allowed):
    order = {**shop.find_order("1042"), "delivered_days_ago": days}
    assert shop.check_policy(order, reason, False)["allowed"] is allowed


def test_order_agent_writes_only_order(fake_model):
    fake_model([{"order_ids": ["1042"]}])
    assert order_agent(ask("Order 1042 broke")) == {"order": shop.find_order("1042")}


@pytest.mark.parametrize("ids", [[1042], [], None, 1042])
def test_order_agent_tolerates_a_badly_shaped_answer(fake_model, ids):
    fake_model([{"order_ids": ids}])
    assert order_agent(ask("Order #1042 broke"))["order"]["id"] == "1042"


@pytest.mark.parametrize(
    "text, ids",
    [
        ("I want a refund", []),
        ("I want a refund", ["1042"]),  # the model invented the number
        ("Refund 1042 and 1043", ["1042", "1043"]),
        ("Refund 1042 and 1043", ["1042"]),  # the model missed one
        ("Refund 9999", ["9999"]),
    ],
)
def test_order_agent_reports_error(fake_model, text, ids):
    fake_model([{"order_ids": ids}])
    assert set(order_agent(ask(text))) == {"error"}


def test_policy_agent_allows_a_damaged_item(fake_model):
    fake_model([{"reason": "damaged"}])
    state = {**ask("Order 1042 broke"), "order": shop.find_order("1042")}
    assert policy_agent(state)["policy_decision"]["allowed"] is True


def test_policy_agent_denies_refunded_order(fake_model):
    with closing(shop.connect()) as db, db:
        db.execute("INSERT INTO refunds VALUES ('1042', 80, 'R-1')")
    fake_model([{"reason": "damaged"}])
    state = {**ask("Order 1042 broke"), "order": shop.find_order("1042")}
    assert policy_agent(state)["policy_decision"]["allowed"] is False


def test_agents_report_model_failure(fake_model):
    fake_model([ModelError("offline"), ModelError("offline")])
    state = {**ask("Order 1042 broke"), "order": shop.find_order("1042")}
    assert set(order_agent(state)) == {"error"}
    assert set(policy_agent(state)) == {"error"}
