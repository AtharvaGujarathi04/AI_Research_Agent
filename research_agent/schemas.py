"""All data contracts in one place. Everything the LLM returns is validated against these."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ToolName = Literal["web_search", "fetch_url"]
Confidence = Literal["low", "medium", "high"]
Status = Literal["ok", "insufficient_evidence", "needs_clarification", "error"]


# ----------------------------------------------------------------- planning
class Plan(BaseModel):
    intent: str = Field(description="One-sentence restatement of what the user wants")
    sub_questions: list[str] = Field(min_length=1, max_length=5)
    preferred_tools: list[ToolName] = Field(default_factory=lambda: ["web_search", "fetch_url"])
    assumptions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarifying_question: str | None = None


class Action(BaseModel):
    """One step of the ReAct-style loop: the model picks a tool (or decides to finish)."""

    thought: str = Field(description="Short rationale, kept in the trace")
    tool: Literal["web_search", "fetch_url", "finish"]
    args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("args")
    @classmethod
    def _args_are_strings(cls, v: dict[str, Any]) -> dict[str, Any]:
        return {k: str(x) for k, x in v.items()}


# ------------------------------------------------------------------- tools
class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str = ""


class Page(BaseModel):
    url: str
    title: str = ""
    text: str


class ToolResult(BaseModel):
    ok: bool
    tool: str
    data: Any = None
    error: str | None = None
    elapsed_s: float = 0.0
    attempts: int = 1


# ---------------------------------------------------------------- evidence
class Evidence(BaseModel):
    id: str  # S1, S2, ... what the LLM cites
    url: str
    title: str
    text: str  # what the synthesizer sees (relevant excerpts only)
    fetched: bool  # True = full page read, False = search snippet only
    score: float  # 0..1 relevance * authority heuristic
    flags: list[str] = Field(default_factory=list)


# ------------------------------------------------------------ final output
class RawFinding(BaseModel):
    claim: str
    source_ids: list[str]


class Synthesis(BaseModel):
    """What the synthesis LLM call must return."""

    short_answer: str
    key_findings: list[RawFinding] = Field(min_length=1)
    confidence: Confidence
    confidence_reason: str = ""
    limitations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    claim: str
    source_ids: list[str]
    grounded: bool = True  # False = failed the cheap grounding check


class SourceRef(BaseModel):
    id: str
    title: str
    url: str
    score: float
    fetched: bool


class FinalAnswer(BaseModel):
    """The deterministic, user-facing output contract."""

    question: str
    status: Status
    short_answer: str
    key_findings: list[Finding]
    sources: list[SourceRef]
    confidence: Confidence
    confidence_reason: str
    limitations: list[str]
    assumptions: list[str]
    next_steps: list[str]
    meta: dict[str, Any] = Field(default_factory=dict)
