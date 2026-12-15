"""Tunable limits. Defaults are deliberately conservative (cost + latency + safety)."""
from dataclasses import dataclass


@dataclass
class Config:
    max_steps: int = 8  # hard cap on tool calls per question (cost/latency bound)
    max_consecutive_failures: int = 3  # abort the loop if tools keep failing
    tool_timeout_s: float = 15.0
    tool_retries: int = 2  # retries AFTER the first attempt, exponential backoff
    llm_retries: int = 2  # re-asks when the LLM returns malformed JSON
    min_evidence_score: float = 0.30  # below this a source is dropped as weak/noisy
    min_relevance: float = 0.30  # hard gate: share of question keywords a page must contain
    max_evidence: int = 6  # sources passed to the synthesizer
    max_chars_per_source: int = 1500  # excerpt budget per source
    max_question_chars: int = 500
    runs_dir: str = "runs"
