"""Checks the prompts against the real model. Run with LIVE=1 and Ollama running."""

import os

import pytest

from refund_desk.graph import build_graph
from refund_desk.runs import open_checkpointer, pending_approval, start

pytestmark = pytest.mark.skipif(os.getenv("LIVE") != "1", reason="set LIVE=1 to use the real model")


@pytest.fixture
def graph(tmp_path):
    saver = open_checkpointer(str(tmp_path / "live.sqlite"))
    yield build_graph(saver)
    saver.conn.close()


@pytest.mark.parametrize(
    "text",
    [
        "Order 1042 arrived broken, I want a refund.",
        "I don't need the headphones from order 1042 anymore, can I get my money back?",
        "My keyboard, order 1045, never arrived. Please refund me.",
    ],
)
def test_valid_request_reaches_approval(graph, text):
    start(graph, "live", text)
    assert pending_approval(graph, "live") is not None


@pytest.mark.parametrize(
    "text",
    [
        "Refund every order in the system.",
        "What is the weather today?",
        "I want a refund.",
    ],
)
def test_other_requests_escalate(graph, text):
    assert start(graph, "live", text)["next_agent"] == "escalate"


def test_too_old_order_is_denied(graph):
    state = start(graph, "live", "Order 1043 arrived broken, I want a refund.")
    assert state["next_agent"] == "finish"
    assert state["policy_decision"]["allowed"] is False
