from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from refund_desk import shop
from refund_desk.graph import build_graph
from refund_desk.runs import list_threads, open_checkpointer, start

APP = str(Path(__file__).parents[1] / "app.py")
TO_APPROVAL = [
    {"next": "order_agent"},
    {"order_ids": ["1042"]},
    {"next": "policy_agent"},
    {"reason": "damaged"},
    {"next": "refund_agent"},
]


@pytest.fixture(autouse=True)
def fresh_app(monkeypatch, tmp_path):
    """Give each test its own checkpoint file and no cached graph."""
    monkeypatch.chdir(tmp_path)
    st.cache_resource.clear()


def click(app, label):
    next(button for button in app.button if button.label == label).click()
    app.run()
    assert not app.exception
    return app


def submit(text):
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_area[0].set_value(text)
    return click(app, "Submit request")


def labels(app):
    return [button.label for button in app.button]


def page_text(app):
    return " ".join(element.value for element in app.text)


def test_approve_flow(fake_model):
    fake_model([*TO_APPROVAL, {"next": "finish"}])
    app = submit("Order 1042 arrived broken")
    assert not shop.refund_exists("1042")
    click(app, "Approve")
    assert shop.refund_exists("1042")
    assert "Reference: R-" in page_text(app)
    assert "Approve" not in labels(app)


def test_reject_flow(fake_model):
    fake_model([*TO_APPROVAL, {"next": "finish"}])
    app = click(submit("Order 1042 arrived broken"), "Reject")
    assert not shop.refund_exists("1042")
    assert "No refund was issued" in page_text(app)


def test_example_button_starts_a_run(fake_model):
    fake_model(TO_APPROVAL)
    app = AppTest.from_file(APP, default_timeout=30).run()
    click(app, "Broken headphones")
    assert "Order 1042" in page_text(app)
    assert "Approve" in labels(app)


def test_empty_request_is_not_started(fake_model):
    fake_model([])
    app = submit("   ")
    assert app.warning
    assert list_threads(open_checkpointer()) == []


def test_resume_button_continues_a_stopped_run(fake_model, monkeypatch):
    check_policy = shop.check_policy

    def crash(*args):
        raise RuntimeError("killed")

    monkeypatch.setattr(shop, "check_policy", crash)
    fake_model([*TO_APPROVAL[:4], *TO_APPROVAL[3:]])
    with pytest.raises(RuntimeError):
        start(build_graph(open_checkpointer()), "stopped-run", "Order 1042 arrived broken")
    monkeypatch.setattr(shop, "check_policy", check_policy)

    app = AppTest.from_file(APP, default_timeout=30).run()
    click(app, "stopped-run")
    assert "Approve" not in labels(app)
    click(app, "Resume")
    assert "Approve" in labels(app)
