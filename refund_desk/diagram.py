"""Draws the graph for the web page, colored by how far the run has got."""

from refund_desk.graph import LAST_STEPS, WORKERS

ACTIVE = "#f59e0b"  # running, or waiting for a human
DONE = "#22c55e"
IDLE = "#94a3b8"


def draw(visited: list[str], active: str | None = None) -> str:
    """Return the picture in Graphviz's DOT language."""

    def color(node):
        if node == active:
            return ACTIVE
        return DONE if node in visited else IDLE

    lines = [
        "digraph {",
        'bgcolor="transparent"; rankdir=LR;',
        'node [shape=box, style="rounded,filled", fontname="sans-serif", penwidth=0];',
        f'edge [color="{IDLE}"];',
    ]
    for node in ["supervisor", *WORKERS, *LAST_STEPS]:
        lines.append(f'{node} [fillcolor="{color(node)}"];')
    lines += [f"supervisor -> {node} [dir=both];" for node in WORKERS]
    lines += [f"supervisor -> {node};" for node in LAST_STEPS]
    return "\n".join([*lines, "}"])
