"""CLI:  python -m research_agent "your question" [--offline] [--json] [-v]"""
import argparse
import sys

from .agent import ResearchAgent
from .config import Config
from .llm import LLMError, make_llm
from .render import to_markdown
from .tools import default_tools
from .trace import Tracer


def build_agent(offline: bool, provider: str = "auto", model: str | None = None, cfg: Config | None = None,
                verbose: bool = False, persist_trace: bool = True) -> ResearchAgent:
    cfg = cfg or Config()
    tracer = Tracer(cfg.runs_dir, verbose=verbose, persist=persist_trace)
    if offline:
        from .offline import MockLLM, offline_tools
        return ResearchAgent(MockLLM(), offline_tools(), cfg, tracer, mode="offline (fixtures + mock LLM)")
    return ResearchAgent(make_llm(provider, model), default_tools(), cfg, tracer, mode="live")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="research_agent", description="Plan -> search/fetch -> filter -> cited, structured answer")
    p.add_argument("question", help="research question (quote it)")
    p.add_argument("--offline", action="store_true", help="fixture pages + mock LLM; no API key or network needed")
    p.add_argument("--provider", choices=["auto", "openai", "anthropic"], default="auto")
    p.add_argument("--model", help="override model name (or set RESEARCH_MODEL)")
    p.add_argument("--max-steps", type=int, default=Config.max_steps, help="max tool calls (default %(default)s)")
    p.add_argument("--json", action="store_true", help="print the structured JSON instead of Markdown")
    p.add_argument("-v", "--verbose", action="store_true", help="stream the agent's trace to stderr")
    args = p.parse_args(argv)

    try:
        agent = build_agent(args.offline, args.provider, args.model, Config(max_steps=args.max_steps), args.verbose)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    answer = agent.run(args.question)
    print(answer.model_dump_json(indent=2) if args.json else to_markdown(answer))
    return 0 if answer.status in ("ok", "needs_clarification") else 1
