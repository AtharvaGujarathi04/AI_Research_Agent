# Demo video script (3–5 minutes)

Record your terminal (and optionally the README). Suggested flow and what to say:

**0:00 – Intro (20s).** "This is a small research agent: plan → tools → filter → structured, cited answer. One agent with two tools, bounded loop, and the focus is reliability."

**0:20 – Architecture (40s).** Show the README diagram. Mention: planner, ReAct-style tool loop with a step budget, code-based filtering, synthesis, then code-based verification (citations, grounding, confidence cap).

**1:00 – Happy path (90s).** Live run (needs your API key) with `-v` so the trace streams:
```bash
python -m research_agent "Compare the top 3 open-source vector databases for a startup building RAG products." -v
```
Point out: the plan, the model choosing search then fetch, filtered-out sources with reasons, and the final sections (short answer, findings with [S1] ids, sources, confidence + reason, limitations, next steps).
(If you can't run live, use `--offline` and say clearly it uses fixtures and a mock LLM.)

**2:30 – Failure / edge case (80s).** Pick one or two:
```bash
python eval/run_eval.py --offline --only prompt_injection     # injected page is stripped and flagged
python eval/run_eval.py --offline --only search_tool_down     # tool failure -> honest insufficient_evidence
python -m research_agent "best database?"                     # vague -> asks a clarifying question
```
Show `samples/sample_3_tool_failure.md` or the verbose trace: retries, then "insufficient evidence", no invented answer.

**3:50 – Evaluation (40s).** `python eval/run_eval.py --offline` → show the 12-case table. Mention the two bugs it exposed (authority beating relevance; incomplete injection regex) and that results are offline-only for the fault cases.

**4:30 – Limits & next steps (20s).** Keyword-based filter, lexical grounding check, no cache/parallelism, live results to be recorded; next: LLM-judge, cache, async, golden set.
