"""The critical tool, and the agent that must ask a human before using it."""

import uuid
from contextlib import closing

from langchain_core.tools import tool
from langgraph.types import interrupt

from refund_desk import shop
from refund_desk.state import RefundState

PAYMENT_ATTEMPTS = 3


class PaymentError(Exception):
    """The payment provider did not accept the refund."""


def _pay(order: dict) -> None:
    """Pretend payment provider. Order 1046 always fails, for the demo."""
    if order["payment_fails"]:
        raise PaymentError("The payment provider is not responding.")


def _pay_with_retries(order: dict) -> None:
    for attempt in range(1, PAYMENT_ATTEMPTS + 1):
        try:
            return _pay(order)
        except PaymentError:
            if attempt == PAYMENT_ATTEMPTS:
                raise


@tool
def issue_refund(order_id: str) -> dict:
    """Refund an order in full. An order can be refunded only once."""
    order = shop.find_order(order_id)
    # One transaction: the row is claimed first, and undone if the payment fails.
    with closing(shop.connect()) as db, db:
        claimed = db.execute(
            "INSERT OR IGNORE INTO refunds VALUES (?, ?, ?)",
            (order_id, order["amount"], f"R-{uuid.uuid4().hex[:8]}"),
        ).rowcount
        if claimed:
            _pay_with_retries(order)
        amount, refund_id = db.execute(
            "SELECT amount, refund_id FROM refunds WHERE order_id = ?", (order_id,)
        ).fetchone()
    return {"refund_id": refund_id, "order_id": order_id, "amount": amount}


def refund_agent(state: RefundState) -> dict:
    order = state["order"]
    # On resume LangGraph runs this function again from its first line,
    # so nothing with a side effect may come before interrupt().
    decision = interrupt(
        {
            "order_id": order["id"],
            "item": order["item"],
            "amount": order["amount"],
            "explanation": state["policy_decision"]["explanation"],
        }
    )
    if decision != "approved":
        return {"approval": "rejected"}
    try:
        result = issue_refund.invoke({"order_id": order["id"]})
    except PaymentError as error:
        return {"approval": "approved", "error": f"{error} Tried {PAYMENT_ATTEMPTS} times."}
    return {"approval": "approved", "refund_result": result}
