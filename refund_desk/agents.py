"""The two agents that read the customer's message.

The model only extracts facts from the text. Python code checks those facts
and makes the decision.
"""

import re

from refund_desk import llm, shop
from refund_desk.state import RefundState

ORDER_PROMPT = """Find the order numbers in this customer message.
Reply with JSON only: {{"order_ids": ["..."]}}. Use an empty list if there are none.

Customer message: {message}"""

POLICY_PROMPT = """Why does this customer want a refund? Choose one reason:
- damaged: the item arrived broken, faulty, or stopped working
- changed_mind: the item works but the customer does not want it
- not_received: the item never arrived
- other: anything else, or no reason given
Reply with JSON only: {{"reason": "..."}}.

Customer message: {message}"""


def order_agent(state: RefundState) -> dict:
    message = state["messages"][0].content
    try:
        answer = llm.ask_json(ORDER_PROMPT.format(message=message))
    except llm.ModelError as error:
        return {"error": str(error)}

    found = answer.get("order_ids")
    found = found if isinstance(found, list) else [found]

    # Ignore ids the model invented, and add real orders that it missed.
    numbers = set(re.findall(r"\d+", message))
    ids = {str(order_id) for order_id in found} & numbers
    ids |= {number for number in numbers if shop.find_order(number)}

    if len(ids) != 1:
        return {"error": f"The message must name exactly one order. It names {len(ids)}."}
    order_id = ids.pop()
    order = shop.find_order(order_id)
    if order is None:
        return {"error": f"Order {order_id} does not exist."}
    return {"order": order}


def policy_agent(state: RefundState) -> dict:
    message = state["messages"][0].content
    try:
        answer = llm.ask_json(POLICY_PROMPT.format(message=message))
    except llm.ModelError as error:
        return {"error": str(error)}

    order = state["order"]
    already_refunded = shop.refund_exists(order["id"])
    return {"policy_decision": shop.check_policy(order, answer.get("reason"), already_refunded)}
