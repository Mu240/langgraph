"""Start, pause and resume runs. Every run is saved in SQLite under its thread_id."""

import sqlite3

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command


def open_checkpointer(path: str = "checkpoints.sqlite") -> SqliteSaver:
    # Streamlit serves each click from a different Python thread.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _run(graph, thread_id: str, graph_input, on_step=None) -> dict:
    # "sync" writes each checkpoint to disk before the next agent starts,
    # so killing the app loses at most the step that was running.
    events = graph.stream(
        graph_input, _config(thread_id), stream_mode="tasks", durability="sync"
    )
    for event in events:
        if on_step and "input" in event:  # an agent is starting, not finishing
            on_step(event["name"])
    return graph.get_state(_config(thread_id)).values


def start(graph, thread_id: str, text: str, on_step=None) -> dict:
    """Begin a run. on_step is called with each agent's name as it starts."""
    if graph.get_state(_config(thread_id)).values:
        raise ValueError(f"Thread {thread_id} is already in use.")
    return _run(graph, thread_id, {"messages": [HumanMessage(text)]}, on_step)


def continue_run(graph, thread_id: str, on_step=None) -> dict:
    """Carry on from the last checkpoint. No input means nothing new is added."""
    return _run(graph, thread_id, None, on_step)


def pending_approval(graph, thread_id: str) -> dict | None:
    interrupts = graph.get_state(_config(thread_id)).interrupts
    return interrupts[0].value if interrupts else None


def is_stopped(graph, thread_id: str) -> bool:
    """True when a run was cut off mid-way, rather than finished or waiting for a human."""
    saved = graph.get_state(_config(thread_id))
    return bool(saved.next) and not saved.interrupts


def steps(graph, thread_id: str) -> list[str]:
    """The nodes of this run in order. The last one may still be waiting."""
    history = reversed(list(graph.get_state_history(_config(thread_id))))
    return [node for saved in history for node in saved.next if node != "__start__"]


def decide(graph, thread_id: str, decision: str, on_step=None) -> dict:
    if pending_approval(graph, thread_id) is None:
        raise ValueError(f"Thread {thread_id} is not waiting for approval.")
    return _run(graph, thread_id, Command(resume=decision), on_step)


def list_threads(checkpointer: SqliteSaver) -> list[str]:
    """Saved thread ids, most recently active first."""
    ids = (saved.config["configurable"]["thread_id"] for saved in checkpointer.list(None))
    return list(dict.fromkeys(ids))
