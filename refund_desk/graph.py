"""Connects the supervisor and the agents into one graph."""

from langgraph.graph import END, START, StateGraph

from refund_desk.agents import order_agent, policy_agent
from refund_desk.refund import refund_agent
from refund_desk.replies import escalate, finish
from refund_desk.state import RefundState
from refund_desk.supervisor import supervisor

WORKERS = {
    "order_agent": order_agent,
    "policy_agent": policy_agent,
    "refund_agent": refund_agent,
}
LAST_STEPS = {"finish": finish, "escalate": escalate}


def build_graph(checkpointer):
    builder = StateGraph(RefundState)
    builder.add_node("supervisor", supervisor)
    builder.add_edge(START, "supervisor")

    for name, node in WORKERS.items():
        builder.add_node(name, node)
        builder.add_edge(name, "supervisor")
    for name, node in LAST_STEPS.items():
        builder.add_node(name, node)
        builder.add_edge(name, END)

    # The only branching edge: it goes wherever the supervisor wrote in next_agent.
    builder.add_conditional_edges(
        "supervisor", lambda state: state["next_agent"], [*WORKERS, *LAST_STEPS]
    )
    return builder.compile(checkpointer=checkpointer)
