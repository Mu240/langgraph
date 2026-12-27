from refund_desk.diagram import ACTIVE, DONE, IDLE, draw


def color_of(dot, node):
    line = next(line for line in dot.splitlines() if line.strip().startswith(f"{node} ["))
    return next(color for color in (ACTIVE, DONE, IDLE) if color in line)


def test_nodes_are_colored_by_progress():
    dot = draw(["supervisor", "order_agent", "supervisor"], active="supervisor")
    assert color_of(dot, "supervisor") == ACTIVE
    assert color_of(dot, "order_agent") == DONE
    assert color_of(dot, "refund_agent") == IDLE


def test_every_agent_is_drawn():
    dot = draw([])
    for node in ("supervisor", "order_agent", "policy_agent", "refund_agent", "finish", "escalate"):
        assert color_of(dot, node) == IDLE
