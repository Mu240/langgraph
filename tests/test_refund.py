import pytest
from langgraph.graph import END, START, StateGraph

from refund_desk import shop
from refund_desk.refund import issue_refund, refund_agent
from refund_desk.runs import (
    continue_run,
    decide,
    is_stopped,
    list_threads,
    open_checkpointer,
    pending_approval,
    start,
    steps,
)
from refund_desk.state import RefundState


def refund_only_graph(checkpointer, order_id="1042"):
    """The refund agent alone, given an order that policy already allowed."""

    def allowed_order(state):
        return {
            "order": shop.find_order(order_id),
            "policy_decision": {"allowed": True, "explanation": "Damaged."},
        }

    builder = StateGraph(RefundState)
    builder.add_node("allowed_order", allowed_order)
    builder.add_node("refund_agent", refund_agent)
    builder.add_edge(START, "allowed_order")
    builder.add_edge("allowed_order", "refund_agent")
    builder.add_edge("refund_agent", END)
    return builder.compile(checkpointer=checkpointer)


@pytest.fixture
def checkpointer(tmp_path):
    saver = open_checkpointer(str(tmp_path / "checkpoints.sqlite"))
    yield saver
    saver.conn.close()


@pytest.fixture
def graph(checkpointer):
    graph = refund_only_graph(checkpointer)
    start(graph, "t1", "Order 1042 broke")
    return graph


def test_nothing_is_refunded_before_a_decision(graph):
    assert pending_approval(graph, "t1") == {
        "order_id": "1042",
        "item": "Headphones",
        "amount": 80,
        "explanation": "Damaged.",
    }
    assert not shop.refund_exists("1042")


def test_approve_refunds_once(graph):
    state = decide(graph, "t1", "approved")
    assert state["approval"] == "approved"
    assert state["refund_result"]["amount"] == 80
    assert shop.refund_exists("1042")
    with pytest.raises(ValueError):  # a second click
        decide(graph, "t1", "approved")


@pytest.mark.parametrize("decision", ["rejected", "yes", ""])
def test_anything_but_approved_refunds_nothing(graph, decision):
    state = decide(graph, "t1", decision)
    assert state["approval"] == "rejected"
    assert "refund_result" not in state
    assert not shop.refund_exists("1042")


def test_replayed_tool_returns_the_same_refund():
    first = issue_refund.invoke({"order_id": "1042"})
    assert issue_refund.invoke({"order_id": "1042"}) == first


def test_payment_failure_becomes_error(checkpointer):
    graph = refund_only_graph(checkpointer, "1046")
    start(graph, "t1", "Order 1046 broke")
    state = decide(graph, "t1", "approved")
    assert "error" in state
    assert "refund_result" not in state
    assert not shop.refund_exists("1046")


def test_resume_after_restart(tmp_path):
    path = str(tmp_path / "restart.sqlite")
    before = open_checkpointer(path)
    start(refund_only_graph(before), "t1", "Order 1042 broke")
    before.conn.close()

    after = open_checkpointer(path)
    graph = refund_only_graph(after)
    assert pending_approval(graph, "t1")["order_id"] == "1042"
    assert decide(graph, "t1", "approved")["refund_result"]["amount"] == 80
    after.conn.close()


def test_start_refuses_a_used_thread(graph):
    with pytest.raises(ValueError):
        start(graph, "t1", "again")


def test_threads_are_listed_newest_first_and_kept_apart(graph, checkpointer):
    start(graph, "t2", "Order 1042 broke")
    decide(graph, "t2", "rejected")
    assert list_threads(checkpointer) == ["t2", "t1"]
    assert pending_approval(graph, "t1") is not None
    assert pending_approval(graph, "t2") is None


def test_steps_show_the_path_once(graph):
    decide(graph, "t1", "approved")
    assert steps(graph, "t1") == ["allowed_order", "refund_agent"]


def test_each_step_is_reported_as_it_starts(checkpointer):
    seen = []
    graph = refund_only_graph(checkpointer)
    start(graph, "t1", "Order 1042 broke", on_step=seen.append)
    assert seen == ["allowed_order", "refund_agent"]
    decide(graph, "t1", "approved", on_step=seen.append)
    assert seen == ["allowed_order", "refund_agent", "refund_agent"]


def test_a_working_run_cannot_be_started_twice(checkpointer):
    graph = refund_only_graph(checkpointer)
    refused = []

    def from_another_tab(node):
        assert not is_stopped(graph, "t1")
        with pytest.raises(ValueError):
            continue_run(graph, "t1")
        refused.append(node)

    start(graph, "t1", "Order 1042 broke", on_step=from_another_tab)
    decide(graph, "t1", "approved", on_step=from_another_tab)
    assert refused == ["allowed_order", "refund_agent", "refund_agent"]


def test_a_crashed_run_can_be_resumed(checkpointer):
    graph = refund_only_graph(checkpointer)

    def crash(node):
        raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        start(graph, "t1", "Order 1042 broke", on_step=crash)
    assert is_stopped(graph, "t1")
    continue_run(graph, "t1")
    assert pending_approval(graph, "t1") is not None


def test_unknown_thread_has_nothing_to_approve(graph):
    assert pending_approval(graph, "missing") is None
