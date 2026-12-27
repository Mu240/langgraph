import pytest

from refund_desk import llm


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
