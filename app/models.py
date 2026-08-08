"""Pydantic models used for Gemini structured output."""

from typing import Literal

from pydantic import BaseModel, Field


class IntentResult(BaseModel):
    intent: Literal["simple_support", "complex_request", "unknown"]
    reason: str = Field(description="Short reason for the classification.")


class EvaluationResult(BaseModel):
    clarity: float = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    feedback: str
    passed: bool


class SubtaskList(BaseModel):
    subtasks: list[str] = Field(
        description="2 to 3 concise, self-contained subtasks derived from the user's request."
    )
