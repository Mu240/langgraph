"""The last message to the customer.

The text is fixed, not written by the model, so it can never promise
a refund that did not happen.
"""

from langchain_core.messages import AIMessage

from refund_desk import shop
from refund_desk.state import RefundState


def finish(state: RefundState) -> dict:
    refund = state.get("refund_result")
    if refund:
        text = (
            f"Your refund of ${refund['amount']:.2f} for order {refund['order_id']} "
            f"is done. Reference: {refund['refund_id']}."
        )
    elif state.get("approval") == "rejected":
        text = "Our team reviewed your request and declined it. "
        if shop.refund_exists(state["order"]["id"]):  # paid through another request
            text += "This order was already refunded earlier."
        else:
            text += "No refund was issued."
    else:
        text = f"We cannot refund this order. {state['policy_decision']['explanation']}"
    return {"messages": [AIMessage(text)]}


def escalate(state: RefundState) -> dict:
    reason = state.get("error") or "This request needs a person to look at it."
    text = f"We passed your request to a human agent. No refund was issued. Reason: {reason}"
    return {"messages": [AIMessage(text)]}
