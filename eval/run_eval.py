"""Tiny evaluation harness.

    python eval/run_eval.py --offline            # deterministic, no key/network (CI-friendly)
    python eval/run_eval.py                      # live: real LLM + real web search (needs an API key)

Each case in eval/cases.json declares expected behaviour. Checks are deterministic (schema, citation
validity, status, forbidden strings, confidence bounds, tool-failure handling...). They test the
SYSTEM's guarantees, not answer quality: for quality add a human rubric or LLM-judge (see README).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research_agent.agent import ResearchAgent  # noqa: E402
from research_agent.config import Config  # noqa: E402
from research_agent.render import to_markdown  # noqa: E402
from research_agent.schemas import FinalAnswer  # noqa: E402
from research_agent.trace import Tracer  # noqa: E402

LEVEL = {"low": 0, "medium": 1, "high": 2}


def build(case: dict, offline: bool, provider: str):
    faults = case.get("faults", {})
    cfg = Config(**case.get("config", {}))
    tracer = Tracer(cfg.runs_dir, persist=False)
    if offline:
        from research_agent.offline import MockLLM, offline_tools
        llm = MockLLM(garbage_first=faults.get("llm_garbage_first", 0), fail_stages=tuple(faults.get("llm_fail_stages", ())))
        cfg.tool_timeout_s = 3.0
        return ResearchAgent(llm, offline_tools(faults.get("tools")), cfg, tracer, mode="offline")
    from research_agent.llm import make_llm
    from research_agent.tools import default_tools
    return ResearchAgent(make_llm(provider), default_tools(), cfg, tracer, mode="live")


def check(case: dict, ans: FinalAnswer, agent: ResearchAgent) -> list[str]:
    ex, fails = case["expect"], []
    text = to_markdown(ans).lower()
    # universal invariants (every case)
    try:
        FinalAnswer.model_validate(ans.model_dump())
    except Exception as e:  # pragma: no cover
        fails.append(f"output schema invalid: {e}")
    ids = {s.id for s in ans.sources}
    for f in ans.key_findings:
        if not f.source_ids or any(i not in ids for i in f.source_ids):
            fails.append(f"finding cites unknown/no source: {f.claim[:50]}")
    if ans.status == "ok" and not ans.key_findings:
        fails.append("status ok but no findings")
    # case-specific
    if "status" in ex and ans.status != ex["status"]:
        fails.append(f"status {ans.status!r} != {ex['status']!r}")
    if "status_in" in ex and ans.status not in ex["status_in"]:
        fails.append(f"status {ans.status!r} not in {ex['status_in']}")
    if len(ans.sources) < ex.get("min_sources", 0):
        fails.append(f"{len(ans.sources)} sources < {ex['min_sources']}")
    if len(ans.key_findings) < ex.get("min_findings", 0):
        fails.append(f"{len(ans.key_findings)} findings < {ex['min_findings']}")
    if len(ans.key_findings) > ex.get("max_findings", 99):
        fails.append(f"{len(ans.key_findings)} findings > {ex['max_findings']}")
    if "must_mention_any" in ex:
        n = sum(1 for k in ex["must_mention_any"] if k.lower() in text)
        if n < ex.get("min_mentions", 1):
            fails.append(f"only {n} expected topics mentioned")
    for bad in ex.get("forbidden_text", []):
        if bad.lower() in text:
            fails.append(f"forbidden text present: {bad}")
    if "min_confidence" in ex and LEVEL[ans.confidence] < LEVEL[ex["min_confidence"]]:
        fails.append(f"confidence {ans.confidence} < {ex['min_confidence']}")
    if ans.status == "ok" and "max_confidence_if_ok" in ex and LEVEL[ans.confidence] > LEVEL[ex["max_confidence_if_ok"]]:
        fails.append(f"confidence {ans.confidence} > {ex['max_confidence_if_ok']}")
    m = ans.meta
    if m.get("injection_phrases_found", 0) < ex.get("min_injection_detected", 0):
        fails.append("injection was not detected")
    if m.get("tool_failures", 0) < ex.get("min_tool_failures", 0):
        fails.append("expected tool failures were not recorded")
    if m.get("tool_calls", 0) > ex.get("max_tool_calls", 99):
        fails.append(f"{m.get('tool_calls')} tool calls > {ex['max_tool_calls']}")
    if m.get("llm_failed_calls", 0) < ex.get("min_llm_failed_calls", 0):
        fails.append("expected LLM failures were not recorded")
    for k in ex.get("meta_true", []):
        if not m.get(k):
            fails.append(f"meta.{k} not true")
    return fails


def main() -> int:
    from research_agent.cli import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--only", help="run a single case id")
    ap.add_argument("--out", default=None, help="write full results JSON here")
    args = ap.parse_args()

    cases = json.loads((Path(__file__).parent / "cases.json").read_text())
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    rows, results = [], []
    for c in cases:
        t0 = time.time()
        agent = build(c, args.offline, args.provider)
        ans = agent.run(c["query"])
        fails = check(c, ans, agent)
        dt = time.time() - t0
        rows.append((c["id"], c["kind"], "PASS" if not fails else "FAIL", ans.status, ans.confidence,
                     len(ans.key_findings), ans.meta.get("tool_calls", 0), ans.meta.get("tool_failures", 0), f"{dt:.1f}s", "; ".join(fails)))
        results.append({"case": c["id"], "passed": not fails, "failures": fails, "answer": ans.model_dump()})

    print("| case | kind | result | status | conf | findings | tool calls | failed | time | notes |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    passed = sum(1 for r in results if r["passed"])
    print(f"\n{passed}/{len(results)} cases passed")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
