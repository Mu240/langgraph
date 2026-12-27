import pytest
from langchain_core.messages import AIMessage

from refund_desk import llm


class StubModel:
    """Stands in for the chat model. The last reply repeats."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = 0

    def invoke(self, prompt):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(reply)


@pytest.fixture
def waits(monkeypatch):
    """Record the pauses between attempts instead of sleeping."""
    seconds = []
    monkeypatch.setattr("time.sleep", seconds.append)
    return seconds


@pytest.fixture
def stub(monkeypatch, waits):
    def install(*replies):
        model = StubModel(replies)
        monkeypatch.setattr(llm, "get_model", lambda: model)
        return model

    return install


def test_returns_parsed_json(stub):
    stub('{"next": "order_agent"}')
    assert llm.ask_json("x") == {"next": "order_agent"}


def test_retries_then_succeeds(stub):
    model = stub(ConnectionError("offline"), '{"ok": true}')
    assert llm.ask_json("x") == {"ok": True}
    assert model.calls == 2


@pytest.mark.parametrize("reply", ["not json", "[1]"])
def test_gives_up_after_three_attempts(stub, reply):
    model = stub(reply)
    with pytest.raises(llm.ModelError):
        llm.ask_json("x")
    assert model.calls == 3


def test_waits_longer_before_each_retry(stub, waits):
    stub("not json")
    with pytest.raises(llm.ModelError):
        llm.ask_json("x")
    assert waits == [1, 2]


def test_provider_details_are_not_in_the_error(stub):
    stub(RuntimeError("429 rate limit for organization org_123"))
    with pytest.raises(llm.ModelError) as caught:
        llm.ask_json("x")
    assert "org_123" not in str(caught.value)
