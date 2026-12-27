# Customer Support Refund Desk: design

Date: 2026-12-27. Approach and design approved by the team in conversation.

## Intent

University Project 3: a LangGraph supervisor-based multi-agent system with
SQLite checkpointing, a custom state schema and a human approval interrupt.
Four people build it, and each must be able to explain their own part in a viva.

A customer asks for a refund in plain English. Agents look up the order and
check the refund rules. A human approves before any money moves.

## Goals

- Every rubric item can be shown live: routing, state, resume by `thread_id`,
  approve/reject, and a handled failure.
- Free to run. Python only.
- Four parts that a real team would have split the same way.

## Non-goals

Real payments, user accounts, email, Redis, a vector database.

## Anti-goals

- A refund issued without approval, or issued twice.
- Code that a team member cannot explain.

## Graph

```
START > supervisor <> order_agent
                   <> policy_agent
                   <> refund_agent (interrupt > issue_refund)
                    > escalate > END
                    > finish > END
```

The supervisor asks the model for the next step. Python rules then check that
step against the state and override an illegal one. A refund is never reachable
before an order is found and the policy check has allowed it.

## State

| Field | Written by | Read by |
|---|---|---|
| `messages` | input, finish, escalate | supervisor, order_agent, policy_agent |
| `next_agent` | supervisor | the conditional edge |
| `order` | order_agent | supervisor, policy_agent, refund_agent |
| `policy_decision` | policy_agent | supervisor, refund_agent, finish |
| `approval` | refund_agent | supervisor, finish |
| `refund_result` | refund_agent | supervisor, finish |
| `error` | any agent that fails | supervisor, escalate |

## Behaviour

- **Approve:** the refund is issued once and the customer is told.
- **Reject:** nothing is issued and the customer is told.
- **Unknown order, failed tool or model offline:** retry where a retry can help,
  then escalate to a human.
- **Out-of-scope or bulk request** ("refund every order"): refused or escalated.
- **App killed mid-run:** the same `thread_id` resumes from the last checkpoint.
- The refund amount comes from the order record, never from the model.
- The refund tool allows one refund per order, so a replay after a crash is safe.

## Team split

1. **Orchestration:** state schema, supervisor, graph wiring.
2. **Agents and domain:** order and policy agents, prompts, sample orders, rules.
3. **Safety and persistence:** checkpoints, resume, interrupt, refund tool.
4. **App and reliability:** Streamlit UI, retries and escalation, tests, deployment.

The state schema is the shared contract between the four parts.

## Approaches considered

Routing:

- **Model proposes, Python rules check (picked).** Still a real supervisor, and a
  bad model answer cannot cause an unsafe step.
- Model only: simplest, but a small local model can route wrongly in the viva.
- Rules only: fully predictable, but weak as a multi-agent system.

Model hosting:

- **Ollama on the laptop, Groq free tier for the hosted link (picked).** The viva
  does not depend on the internet, and the web app link still works.
- Groq only: faster, but needs internet and is rate limited.
- Ollama only: a hosted app cannot reach a model on the laptop.

## Constraints

- Description and links are due 30 December 2026. Viva is 7 January 2027.
- Free hosting can wipe the SQLite file, so the resume demo runs on the laptop.

## Left to the builder

File layout, prompts, sample data, exact refund rules, UI layout.
