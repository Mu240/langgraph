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
def stub(monkeypatch):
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
