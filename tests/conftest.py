import pytest
from langchain_core.messages import HumanMessage

from refund_desk import llm, shop


def ask(text):
    """The state at the start of a run: one customer message."""
    return {"messages": [HumanMessage(text)]}


@pytest.fixture(autouse=True)
def temporary_shop_database(monkeypatch, tmp_path):
    monkeypatch.setattr(shop, "DB_PATH", str(tmp_path / "shop.sqlite"))


@pytest.fixture
def fake_model(monkeypatch):
    """Replace the model. Pass the answers in the order they will be asked for."""

    def install(answers):
        queue = list(answers)

        def ask_json(prompt):
            answer = queue.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(llm, "ask_json", ask_json)

    return install
