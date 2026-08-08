# LangGraph Support Copilot (POC)

A small, runnable proof-of-concept demonstrating how **LangGraph** can
orchestrate a realistic LLM-powered customer support workflow using
**Google Gemini** as the only LLM provider.

This is a POC, not a production platform: no web UI, no database, no auth,
no persistent memory. The goal is to clearly demonstrate the following
LangGraph patterns in one small, readable codebase:

- Shared typed state
- Sequential chains
- Conditional routing
- Parallel execution (native LangGraph fan-out, not manual threading)
- Evaluator-optimizer loop (capped at one revision)
- Orchestrator-worker pattern (dynamic fan-out via `Send`)
- Structured LLM output (Pydantic models, not hand-parsed JSON)
- Observability via Python's `logging` module
- Deterministic fallback behavior for empty/unknown input (no wasted LLM calls)

---

## Project Overview

The Support Copilot takes a raw customer message and classifies it as one
of three intents:

- **simple_support** — a single, well-defined question. Handled by a
  parallel `draft_response` / `summarize_request` branch, then checked by
  an **evaluator** (clarity + completeness) which triggers at most one
  **optimizer** revision if needed.
- **complex_request** — contains multiple issues. Handled by an
  **orchestrator** that splits the request into 2–3 subtasks, dispatches
  one **worker** per subtask in parallel, then **synthesizes** the worker
  outputs into a single coherent answer.
- **unknown** — not a support request, or too vague. Routed to a
  deterministic **fallback** message with no LLM call.

Empty input is caught before any LLM call is made, anywhere in the graph.

---

## Architecture

```mermaid
flowchart TD
    START --> preprocess_request
    preprocess_request --> classify_intent

    classify_intent -.->|simple_support| draft_response
    classify_intent -.->|simple_support| summarize_request
    classify_intent -.->|complex_request| orchestrator
    classify_intent -.->|unknown| fallback

    draft_response --> merge_results
    summarize_request --> merge_results
    merge_results --> evaluator

    evaluator -.->|PASS| finalizer
    evaluator -.->|NEEDS_REVISION, attempt 0| optimizer
    optimizer --> finalizer

    orchestrator -.->|Send x2-3| worker
    worker --> collect_results
    collect_results --> synthesize_answer
    synthesize_answer --> finalizer

    fallback --> finalizer
    finalizer --> END
```

### Workflow Patterns Demonstrated

| Pattern | Where |
|---|---|
| Shared state | `app/state.py` (`SupportState` TypedDict, used by every node) |
| Sequential chain | `preprocess_request` → `classify_intent` |
| Conditional routing | `app/router.py` (`route_request`, a LangGraph conditional edge) |
| Parallelization | `draft_response` \|\| `summarize_request` → `merge_results` |
| Evaluator-optimizer | `evaluator` → (`optimizer`, max 1x) → `finalizer` |
| Orchestrator-worker | `orchestrator` → dynamic `Send` fan-out to 2-3 `worker`s → `collect_results` → `synthesize_answer` |
| Observability | `app/logging_config.py` + `logs` field in state, structured `logging` output |
| Fallback handling | Empty input and `unknown` intent both short-circuit with zero LLM calls |

---

## Requirements

- Python 3.11+
- A Google Gemini API key (get one at https://aistudio.google.com/apikey)
- Internet access to reach the Gemini API

---

## Windows Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set your key:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Then run:

```powershell
python demo.py
```

---

## macOS / Linux Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GOOGLE_API_KEY`, then run:

```bash
python demo.py
```

---

## Running

```bash
python demo.py
```

```text
Support Copilot

Type your support question.
Type 'exit' to quit.

You: How can I reset my password?

[workflow logs printed to terminal]

Copilot:
Here are the steps to reset your password...

You: exit
Goodbye!
```

Each request creates a fresh graph invocation — no conversation memory is
kept between turns, by design (see Implementation Notes below).

---

## LLM Provider: Google Gemini

This project uses **Google Gemini exclusively**, via `langchain-google-genai`.
All model access goes through a single function:

```python
from app.llm import get_llm

llm = get_llm()
```

`app/llm.py` reads configuration from environment variables and never
hard-codes an API key or model name:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

`gemini-2.5-flash` is used by default for low latency and low cost, which
is appropriate for a support-copilot POC. No API key is ever printed to
logs, tests, or this README.

### Structured output

Rather than asking Gemini for free-text JSON and parsing it by hand, nodes
that need structured data use `llm.with_structured_output(PydanticModel)`
(see `app/models.py`):

- `IntentResult` — used by `classify_intent`
- `EvaluationResult` — used by `evaluator`
- `SubtaskList` — used by `orchestrator`

---

## Test Prompts

### Test 1 — Simple request
```text
How can I reset my password?
```
Expected: `simple_support` → parallel draft/summary → evaluator →
(possibly optimizer) → final response.

### Test 2 — Complex request
```text
I cannot access my account and I also need to change my billing information. What should I do?
```
Expected: `complex_request` → orchestrator → 2–3 workers → synthesis →
final response.

### Test 3 — Unknown request
```text
Tell me something interesting.
```
Expected: `unknown` → fallback → final response, no draft/evaluator calls.

### Test 4 — Empty request
```text
(empty string)
```
Expected: deterministic fallback message, **zero LLM calls** anywhere in
the graph.

---

## Tests

Automated tests live in `tests/test_graph.py` and use a mocked LLM
(`tests/conftest.py`) — **no real API key is required** to run them.

```bash
pytest -v
```

Covered:
1. Graph compiles
2. Empty input handled with no LLM calls
3. Unknown intent routes to fallback
4. `route_request` returns the expected branch(es) for each intent
5. Evaluator returns a structured result
6. Evaluator→optimizer loop never exceeds one revision
7. Complex requests produce 2–3 subtasks
8. Worker fan-out creates one `Send` per subtask
9. Worker outputs merge correctly via the `operator.add` state reducer
10. Full end-to-end run for the simple-support path
11. Full end-to-end run for the complex-request path (orchestrator + workers + synthesis)

---

## Example Log Output

```text
2026-08-07 08:12:57 [INFO] NODE=preprocess_request START
2026-08-07 08:12:57 [INFO] NODE=preprocess_request DONE
2026-08-07 08:12:57 [INFO] NODE=classify_intent START
2026-08-07 08:12:57 [INFO] NODE=classify_intent INTENT=simple_support
2026-08-07 08:12:57 [INFO] ROUTER=route_request INTENT_DETECTED=simple_support
2026-08-07 08:12:57 [INFO] ROUTER=route_request TARGET=draft_response,summarize_request (parallel)
2026-08-07 08:12:57 [INFO] PARALLEL=draft_response START
2026-08-07 08:12:57 [INFO] PARALLEL=draft_response DONE
2026-08-07 08:12:57 [INFO] PARALLEL=summarize_request START
2026-08-07 08:12:57 [INFO] PARALLEL=summarize_request DONE
2026-08-07 08:12:57 [INFO] MERGE=merge_results START
2026-08-07 08:12:57 [INFO] [MERGE] Combining outputs
2026-08-07 08:12:57 [INFO] NODE=evaluator START
2026-08-07 08:12:57 [INFO] EVALUATOR clarity=0.5 completeness=0.9 result=NEEDS_REVISION
2026-08-07 08:12:57 [INFO] NODE=optimizer START
2026-08-07 08:12:57 [INFO] [OPTIMIZER] Revising response
2026-08-07 08:12:57 [INFO] [OPTIMIZER] Revision completed
2026-08-07 08:12:57 [INFO] NODE=finalizer START
2026-08-07 08:12:57 [INFO] NODE=finalizer DONE
2026-08-07 08:12:57 [INFO] WORKFLOW=COMPLETED
```

For the empty-input path (no LLM calls at all):

```text
2026-08-07 08:11:53 [INFO] NODE=preprocess_request START
2026-08-07 08:11:53 [INFO] NODE=preprocess_request EMPTY_INPUT
2026-08-07 08:11:53 [INFO] NODE=classify_intent START
2026-08-07 08:11:53 [INFO] NODE=classify_intent INTENT=unknown (empty input)
2026-08-07 08:11:53 [INFO] ROUTER=route_request INTENT_DETECTED=unknown
2026-08-07 08:11:53 [INFO] ROUTER=route_request TARGET=fallback
2026-08-07 08:11:53 [INFO] NODE=fallback START (deterministic, no LLM call)
2026-08-07 08:11:53 [INFO] NODE=finalizer START
2026-08-07 08:11:53 [INFO] NODE=finalizer DONE
2026-08-07 08:11:53 [INFO] WORKFLOW=COMPLETED
```

---

## Project Structure

```text
langgraph-support-copilot/
├── app/
│   ├── __init__.py
│   ├── state.py            # Shared SupportState TypedDict (with reducers)
│   ├── graph.py             # Graph construction & wiring
│   ├── router.py            # Conditional routing logic
│   ├── models.py            # Pydantic models for structured LLM output
│   ├── llm.py                # Gemini initialization (single source of truth)
│   ├── logging_config.py    # Centralized logging setup
│   │
│   └── nodes/
│       ├── __init__.py
│       ├── preprocess.py    # Request cleaning (LLM)
│       ├── classify.py      # Intent classification (LLM, structured)
│       ├── draft.py         # Draft response (LLM)
│       ├── summarize.py     # Request summary (LLM)
│       ├── evaluator.py     # Evaluation + routing (LLM, structured)
│       ├── optimizer.py     # Response revision, max 1x (LLM)
│       ├── orchestrator.py  # Subtask decomposition (LLM, structured)
│       ├── worker.py        # Per-subtask processing + Send fan-out (LLM)
│       ├── synthesizer.py   # Combines worker outputs (LLM)
│       └── finalizer.py     # Deterministic final response selection
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py          # Mocked LLM fixture
│   └── test_graph.py
│
├── demo.py                  # CLI entrypoint
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Implementation Notes / Assumptions

- **State reducers**: `worker_outputs` and `logs` use
  `Annotated[list[str], operator.add]` in `SupportState`, because multiple
  parallel branches (the draft/summarize pair, and the dynamic worker
  fan-out) write to these keys in the same super-step. Without a reducer,
  LangGraph raises `InvalidUpdateError` on concurrent writes to the same key.
- **Routing returns a list**: `route_request` returns a list of target node
  names rather than a single string, so the `simple_support` case can fan
  out to `draft_response` and `summarize_request` in one conditional edge,
  while `complex_request`/`unknown` route to a single node.
- **Worker fan-out** uses LangGraph's `Send` API (`assign_workers` in
  `app/nodes/worker.py`) so the number of workers matches the number of
  subtasks (2–3) without hard-coding worker node names.
- **No persistent memory**: each CLI turn is an independent graph
  invocation, per the POC scope.
- **Deterministic branches never call the LLM**: empty input and the
  `fallback`/`finalizer` message selection are plain Python, not prompts.

## Limitations

- This is a POC: there is no retry/backoff around Gemini API errors beyond
  what `langchain-google-genai` provides by default.
- No conversation memory across turns.
- No persistence of past runs (nothing is written to disk beyond source code).
- No authentication, rate limiting, or multi-user support — not in scope.
