"""Automated tests for the Support Copilot graph. LLM calls are mocked."""

from app.graph import build_graph
from app.nodes.evaluator import evaluation_router
from app.nodes.worker import assign_workers
from app.router import route_request


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_empty_input_is_handled_without_llm():
    """Empty input must short-circuit deterministically, no LLM call needed."""
    graph = build_graph()
    result = graph.invoke({"user_input": "", "logs": []})
    assert result["final_response"] == "Please enter a support question so I can help."
    assert result["intent"] == "unknown"


def test_unknown_intent_routes_to_fallback(mock_llm):
    """Force an unknown classification and confirm the fallback path triggers."""

    def fake_structured_invoke(_prompt):
        from app.models import IntentResult

        return IntentResult(intent="unknown", reason="not support related")

    mock_llm.with_structured_output = lambda model_cls: type(
        "S", (), {"invoke": staticmethod(fake_structured_invoke)}
    )()

    graph = build_graph()
    result = graph.invoke({"user_input": "Tell me something interesting.", "logs": []})
    assert result["intent"] == "unknown"
    assert "not sure I understood" in result["final_response"]


def test_route_request_returns_expected_branch():
    assert route_request({"intent": "simple_support"}) == [
        "draft_response",
        "summarize_request",
    ]
    assert route_request({"intent": "complex_request"}) == ["orchestrator"]
    assert route_request({"intent": "unknown"}) == ["fallback"]
    assert route_request({"intent": "not_a_real_intent"}) == ["fallback"]


def test_evaluator_returns_structured_result(mock_llm):
    from app.nodes.evaluator import evaluator

    state = {"cleaned_request": "How do I reset my password?", "draft_response": "Click reset."}
    result = evaluator(state)
    assert "clarity" in result["evaluation"]
    assert "completeness" in result["evaluation"]
    assert isinstance(result["revision_needed"], bool)


def test_evaluation_router_limits_to_one_revision():
    # First failure -> optimizer
    assert evaluation_router({"revision_needed": True, "optimization_attempts": 0}) == "optimizer"
    # Already attempted once -> must go straight to finalizer, no infinite loop
    assert evaluation_router({"revision_needed": True, "optimization_attempts": 1}) == "finalizer"
    # Passed -> finalizer
    assert evaluation_router({"revision_needed": False, "optimization_attempts": 0}) == "finalizer"


def test_complex_request_produces_subtasks(mock_llm):
    from app.nodes.orchestrator import orchestrator

    state = {"cleaned_request": "I can't log in and also need to update billing."}
    result = orchestrator(state)
    assert 2 <= len(result["subtasks"]) <= 3


def test_worker_fanout_creates_send_per_subtask():
    sends = assign_workers({"subtasks": ["task 1", "task 2", "task 3"]})
    assert len(sends) == 3
    assert all(s.node == "worker" for s in sends)


def test_worker_outputs_merge_via_reducer(mock_llm):
    from app.nodes.worker import worker

    out1 = worker({"subtask": "task 1", "worker_id": 1})
    out2 = worker({"subtask": "task 2", "worker_id": 2})
    # Each call returns a single-item list; the graph's operator.add reducer
    # is what concatenates them across parallel invocations.
    assert len(out1["worker_outputs"]) == 1
    assert len(out2["worker_outputs"]) == 1


def test_simple_support_end_to_end(mock_llm):
    graph = build_graph()
    result = graph.invoke({"user_input": "How do I reset my password?", "logs": []})
    assert result["intent"] == "simple_support"
    assert result["final_response"]
    assert result["draft_response"]
    assert result["summary"]


def test_complex_request_end_to_end(mock_llm):
    graph = build_graph()
    result = graph.invoke(
        {
            "user_input": "I can't access my account and need to update billing.",
            "logs": [],
        }
    )
    assert result["intent"] in ("simple_support", "complex_request")
    assert result["final_response"]


def test_complex_request_runs_orchestrator_and_workers(mock_llm):
    """Force complex_request classification and verify the full fan-out/fan-in path."""
    from app.models import IntentResult

    original = mock_llm.with_structured_output

    def fake_structured_output(model_cls):
        if model_cls is IntentResult:
            return type(
                "S",
                (),
                {
                    "invoke": staticmethod(
                        lambda _p: IntentResult(intent="complex_request", reason="multi-part")
                    )
                },
            )()
        return original(model_cls)

    mock_llm.with_structured_output = fake_structured_output

    graph = build_graph()
    result = graph.invoke(
        {
            "user_input": "I can't access my account and need to update billing.",
            "logs": [],
        }
    )

    mock_llm.with_structured_output = original

    assert result["intent"] == "complex_request"
    assert 2 <= len(result["subtasks"]) <= 3
    assert len(result["worker_outputs"]) == len(result["subtasks"])
    assert result["final_response"]
