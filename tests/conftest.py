"""
Shared test fixtures.

The real Gemini model is never called in unit tests. `mock_llm` patches
`get_llm` in every node module with a small fake that returns canned
responses, including structured Pydantic outputs.
"""

from dataclasses import dataclass

import pytest

from app.models import EvaluationResult, IntentResult, SubtaskList


@dataclass
class _FakeMessage:
    content: str


class _FakeStructuredLLM:
    """Stands in for llm.with_structured_output(Model)."""

    def __init__(self, model_cls):
        self.model_cls = model_cls

    def invoke(self, _prompt):
        if self.model_cls is IntentResult:
            return IntentResult(intent="simple_support", reason="test reason")
        if self.model_cls is EvaluationResult:
            return EvaluationResult(
                clarity=0.9, completeness=0.9, feedback="Looks good.", passed=True
            )
        if self.model_cls is SubtaskList:
            return SubtaskList(
                subtasks=["Diagnose issue A", "Explain fix for issue B"]
            )
        raise ValueError(f"Unexpected structured output model: {self.model_cls}")


class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI."""

    def invoke(self, prompt):
        return _FakeMessage(content=f"FAKE RESPONSE for: {str(prompt)[:40]}")

    def with_structured_output(self, model_cls):
        return _FakeStructuredLLM(model_cls)


@pytest.fixture
def mock_llm(monkeypatch):
    fake = FakeLLM()

    node_modules = [
        "app.nodes.preprocess",
        "app.nodes.classify",
        "app.nodes.draft",
        "app.nodes.summarize",
        "app.nodes.evaluator",
        "app.nodes.optimizer",
        "app.nodes.orchestrator",
        "app.nodes.worker",
        "app.nodes.synthesizer",
    ]
    for module_path in node_modules:
        monkeypatch.setattr(f"{module_path}.get_llm", lambda: fake)

    return fake
