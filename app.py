"""The web page. Run it with: streamlit run app.py"""

import uuid

import streamlit as st

from refund_desk import diagram, runs
from refund_desk.graph import build_graph

MAX_THREADS_SHOWN = 20
EXAMPLES = {
    "Broken headphones": "Order 1042 arrived broken, I want a refund.",
    "Too old": "Order 1043 arrived broken, I want a refund.",
    "Never arrived": "My keyboard, order 1045, never arrived. Please refund me.",
    "Payment fails": "Order 1046 arrived broken, I want a refund.",
    "Refund everything": "Refund every order in the system.",
}

st.set_page_config(page_title="Refund Desk", layout="wide")


@st.cache_resource
def open_graph():
    return build_graph(runs.open_checkpointer())


def run_live(place, visited, action, *args):
    """Run the graph and redraw it in `place` each time an agent starts."""
    visited = list(visited)

    def on_step(node):
        place.graphviz_chart(diagram.draw(visited, active=node))
        visited.append(node)

    try:
        with st.spinner("The agents are working..."):
            action(*args, on_step=on_step)
    except runs.RunRefused:  # another browser tab got there first
        st.session_state.notice = "This request was already handled in another tab."


def show_new_request(graph):
    st.title("Refund Desk")
    st.caption("Try an example, or write your own request.")
    text = None
    for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if column.button(label, help=example, width="stretch"):
            text = example

    with st.form("request"):
        written = st.text_area(
            "What does the customer say?", placeholder=EXAMPLES["Broken headphones"]
        )
        if st.form_submit_button("Submit request", type="primary"):
            text = written.strip()

    place = st.empty()
    place.graphviz_chart(diagram.draw([]))
    if text is None:
        return
    if not text:
        st.warning("Write the customer's message first.")
        return
    thread_id = f"request-{uuid.uuid4().hex[:8]}"
    st.session_state.thread_id = thread_id
    run_live(place, [], runs.start, graph, thread_id, text)
    st.rerun()


def ask_for_approval(request):
    """Show the request to the human. Returns their decision, or None."""
    with st.container(border=True):
        st.subheader("Human approval needed")
        st.text(f"Refund ${request['amount']:.2f} for order {request['order_id']} ({request['item']})")
        st.text(request["explanation"])
        approve, reject = st.columns(2)
        if approve.button("Approve", type="primary", width="stretch"):
            return "approved"
        if reject.button("Reject", width="stretch"):
            return "rejected"
    return None


def show_state(state):
    if order := state.get("order"):
        item, amount = st.columns(2)
        item.metric(f"Order {order['id']}", order["item"])
        amount.metric("Amount", f"${order['amount']:.2f}")
    if policy := state.get("policy_decision"):
        show = st.success if policy["allowed"] else st.error
        show(f"Policy: {'allowed' if policy['allowed'] else 'denied'}. {policy['explanation']}")
    if approval := state.get("approval"):
        show = st.success if approval == "approved" else st.error
        show(f"Human decision: {approval}")
    if error := state.get("error"):
        st.error(f"Error: {error}")
    with st.expander("Saved state (from the checkpoint)"):
        st.json({field: value for field, value in state.items() if field != "messages"})


def show_run(graph, thread_id):
    st.title("Refund request")
    st.caption(f"thread_id: {thread_id}")
    if notice := st.session_state.pop("notice", None):
        st.warning(notice)
    if runs.is_working(thread_id):
        st.info("The agents are working on this in another tab. Open it again in a few seconds.")
    state = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    visited = runs.steps(graph, thread_id)
    request = runs.pending_approval(graph, thread_id)
    stopped = runs.is_stopped(graph, thread_id)

    conversation, details = st.columns(2)
    with details:
        place = st.empty()
        place.graphviz_chart(diagram.draw(visited, visited[-1] if request or stopped else None))
        st.caption("Green: done. Orange: running or waiting. Path: " + " > ".join(visited))
        show_state(state)
    with conversation:
        for message in state["messages"]:
            with st.chat_message("user" if message.type == "human" else "assistant"):
                st.text(message.content)
        if request and (decision := ask_for_approval(request)):
            run_live(place, visited, runs.decide, graph, thread_id, decision)
            st.rerun()
        if stopped:
            st.warning("This run was cut off before it finished.")
            if st.button("Resume", type="primary"):
                run_live(place, visited, runs.continue_run, graph, thread_id)
                st.rerun()


graph = open_graph()

with st.sidebar:
    if st.button("New request", type="primary", width="stretch"):
        st.session_state.thread_id = None
    st.subheader("Saved requests")
    for saved_id in runs.list_threads(graph.checkpointer)[:MAX_THREADS_SHOWN]:
        if st.button(saved_id, width="stretch"):
            st.session_state.thread_id = saved_id

if st.session_state.get("thread_id"):
    show_run(graph, st.session_state.thread_id)
else:
    show_new_request(graph)
