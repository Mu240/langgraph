# Refund Desk

A customer asks for a refund in plain English. AI agents look up the order and
check the refund rules. A human must approve before the refund is issued.

Built with LangGraph, SQLite and Streamlit. Payments are simulated.

## Run it

You need Python 3.14 and [Ollama](https://ollama.com).

```powershell
ollama pull qwen3.5:4b
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `pytest`. They use a fake model and take a few seconds. To test
the prompts against the real model, which takes about a minute:

```powershell
$env:LIVE = "1"; pytest tests/test_live.py
```

## The graph

```mermaid
graph TD
    START([START]) --> supervisor
    supervisor -->|no order yet| order_agent
    supervisor -->|order found| policy_agent
    supervisor -->|policy allows it| refund_agent
    supervisor -->|refunded, rejected or denied| finish
    supervisor -->|error or out of scope| escalate
    order_agent --> supervisor
    policy_agent --> supervisor
    refund_agent -->|after human decision| supervisor
    finish --> END([END])
    escalate --> END
```

The supervisor asks the model who should act next. `allowed_steps` in
`supervisor.py` then checks the answer against the state. If the model proposes an
illegal step, the rules replace it and the change is logged in the terminal.

The app draws the same graph and lights up each agent as it runs.

## The state

| Field | Written by | Meaning |
|---|---|---|
| `messages` | input, `finish`, `escalate` | the conversation; new messages are appended |
| `next_agent` | `supervisor` | where the graph goes next |
| `order` | `order_agent` | the order record |
| `policy_decision` | `policy_agent` | whether a refund is allowed, and why |
| `approval` | `refund_agent` | `approved` or `rejected` |
| `refund_result` | `refund_agent` | refund reference and amount |
| `error` | the agent that failed | why the run must be escalated |

## Who owns what

| Part | Files | Main choice to explain |
|---|---|---|
| 1. Orchestration | `state.py`, `supervisor.py`, `graph.py` | The model proposes, Python rules check. |
| 2. Agents and domain | `agents.py`, `shop.py`, `orders.json` | The model extracts facts, Python decides. |
| 3. Safety and persistence | `refund.py`, `runs.py` | Interrupt before the tool; one refund per order. |
| 4. App and reliability | `app.py`, `diagram.py`, `llm.py`, `replies.py`, tests | Retry, then escalate; replies are fixed text. |

## Sample orders

| Order | Shows |
|---|---|
| 1042 Headphones | approve and reject |
| 1043 Desk lamp | denied: delivered 60 days ago |
| 1044 Clearance jacket | denied unless damaged |
| 1045 Keyboard | never delivered |
| 1046 Coffee maker | payment always fails |

An order can be refunded only once. To use 1042 again after approving it, stop the
app and delete `shop.sqlite`.

## Viva demo

Before you start, delete `shop.sqlite` and send one request, so that the model is
already loaded. Each request takes about 10 seconds on a small GPU.

1. **Graph and supervisor.** Click "Broken headphones" and follow the graph as each
   agent lights up. Show `allowed_steps`.
2. **State.** Open "Saved state" and say which agent wrote each field.
3. **Checkpoint.** While it waits for approval, press Ctrl+C in the terminal. Start
   the app again and click the same request in the sidebar. To show a cut-off run,
   press Ctrl+C while the agents are working, then use the Resume button.
4. **Human in the loop.** Reject one request, then approve another.
5. **Failure.** Click "Payment fails" and approve it. The payment fails three times
   and the request is escalated.

## Likely questions

**Which edge decides the next agent, and on what?**
The conditional edge after `supervisor`, in `graph.py`. It reads `next_agent`.

**Which state field does each agent write?**
See the state table above.

**Kill the run now and resume it from the checkpoint.**
LangGraph saves the state to `checkpoints.sqlite` after every step. Resuming calls the
graph with the same `thread_id` and no new input, so finished agents do not run again.
The agent that was cut off starts again from its first line.

**Why does `thread_id` matter for checkpoints?**
It is the key each run is saved under. A different `thread_id` is a different run.

**Reject the tool call now. What happens next?**
`interrupt()` returns `rejected`. `refund_agent` writes `approval` and never calls the
tool. The supervisor goes to `finish`, which tells the customer.

**Give the system a task it should refuse or escalate.**
Click "Refund everything". The supervisor escalates it. Even if the model got this
wrong, `order_agent` needs exactly one order number, and a human must still approve.

**What if the app dies between paying and saving the checkpoint?**
The agent runs again. If the refund row was saved, the tool finds it by `order_id`, its
primary key, and returns it without paying again. If the app died before the row was
saved, it would pay again. Our payment is simulated, so nothing is lost. A real provider
would also need the order id as an idempotency key, so that it ignores the repeat.

## Deploy

1. Push this repository to GitHub.
2. On [Streamlit Community Cloud](https://share.streamlit.io), create an app from
   `app.py`.
3. In the app's secrets, add `GROQ_API_KEY = "your key"`. The app then uses Groq
   instead of Ollama.

Anyone with the link can see all requests and press Approve, so do not enter real
customer data. Free hosting can also erase the SQLite files. Show the checkpoint
demo on a laptop.

More detail: [design](docs/superpowers/specs/2026-12-27-refund-desk-design.md),
[build plan](docs/superpowers/plans/2026-12-27-refund-desk.md).
