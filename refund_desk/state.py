"""The shared state. Every agent reads from it and writes only its own fields."""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class RefundState(TypedDict, total=False):
    # add_messages appends to the list. Every other field is overwritten.
    messages: Annotated[list, add_messages]
    next_agent: str  # supervisor
    order: dict  # order_agent
    policy_decision: dict  # policy_agent
    approval: str  # refund_agent
    refund_result: dict  # refund_agent
    error: str  # whichever agent failed
