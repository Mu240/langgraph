"""The supervisor: the model proposes the next agent, the rules check it."""

import logging

from refund_desk import llm
from refund_desk.state import RefundState

log = logging.getLogger(__name__)

PROMPT = """You are the supervisor of a refund desk. Choose who acts next.
- order_agent: looks up the order. Use it first for a refund request about one order.
- policy_agent: checks the refund rules. Use it once the order is found.
- refund_agent: asks a human, then pays. Use it once the policy allows the refund.
- finish: tells the customer the result. Use it when the refund was paid, rejected or denied.
- escalate: hands over to a human. Use it when a step failed, when the message is not a
  refund request, or when it asks for refunds on many or all orders.

Customer message: {message}
Order found: {order}
Policy decision: {policy}
Human decision: {approval}
Refund paid: {refund}
Error: {error}

Reply with JSON only: {{"next": "<name>"}}"""


def allowed_steps(state: RefundState) -> list[str]:
    """The legal next steps. The first one is the default."""
    if state.get("refund_result") or state.get("approval") == "rejected":
        return ["finish"]
    if state.get("error"):
        return ["escalate"]
    if not state.get("order"):
        return ["order_agent", "escalate"]
    if not state.get("policy_decision"):
        return ["policy_agent"]
    if not state["policy_decision"]["allowed"]:
        return ["finish", "escalate"]
    return ["refund_agent"]


def supervisor(state: RefundState) -> dict:
    steps = allowed_steps(state)
    prompt = PROMPT.format(
        message=state["messages"][0].content,
        order=state.get("order") or "not yet",
        policy=state.get("policy_decision") or "not yet",
        approval=state.get("approval") or "not yet",
        refund=state.get("refund_result") or "not yet",
        error=state.get("error") or "none",
    )
    try:
        proposed = llm.ask_json(prompt).get("next")
    except llm.ModelError as error:
        if len(steps) == 1:  # no choice to make, so the model is not needed
            return {"next_agent": steps[0]}
        return {"next_agent": "escalate", "error": str(error)}

    if proposed in steps:
        return {"next_agent": proposed}
    log.warning("Model proposed %r, rules changed it to %r", proposed, steps[0])
    return {"next_agent": steps[0]}
