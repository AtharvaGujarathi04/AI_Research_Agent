# AI Research Agent

A small, production-minded research agent. You ask a research question; it **plans**, **chooses tools**
(web search / page fetch), **filters noisy or unsafe sources**, and returns a **structured, cited answer**
with a confidence level, limitations and next steps. Built for the "Production-Oriented AI Research Agent"
assignment: a focused single-agent system, not a platform.

```
python -m research_agent "Compare the top 3 open-source vector databases for a startup building RAG products."
```

> **Status / honesty note.** All reliability logic (planning loop, retries, schema validation, filtering,
> injection handling, citation checks) is tested in **offline mode** (fixture pages + a deterministic mock LLM).
> The **live path** (real LLM + real DuckDuckGo search) uses the same code but was **not run end-to-end in
> the environment where this was written** (no API key; search host blocked). The real `fetch_url` tool *was* run
> against live pages. See [Known limitations](#known-limitations) and [docs/EVALUATION.md](docs/EVALUATION.md).

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. No key needed: runs the whole pipeline on bundled fixture pages with a mock LLM
python -m research_agent --offline "Compare different approaches to adding memory in an AI support agent."
pytest -q                              # 24 unit tests
python eval/run_eval.py --offline      # 12-case evaluation, deterministic

# 2. Real run: real LLM + live web search
cp .env.example .env                   # put your key in .env (GROQ_API_KEY=..., or OPENAI_/ANTHROPIC_API_KEY)
                                       # ...or `export GROQ_API_KEY=...`; .env is gitignored
python -m research_agent "Research the pros and cons of using a multi-agent architecture for customer support automation." -v
python eval/run_eval.py                # same cases against the live stack (see docs/EVALUATION.md)
```

Useful flags: `--json` (structured output), `-v` (stream the trace to stderr), `--max-steps N`,
`--provider groq|openai|anthropic`, `--model NAME` (or env `RESEARCH_MODEL`). Every run writes a JSONL trace to `runs/`.
Python 3.10+.

## What it produces

The output is a validated Pydantic object (`FinalAnswer`) rendered as Markdown (or JSON with `--json`):
user question → short answer → key findings (each with source ids) → sources used → confidence level
(with reason) → limitations & assumptions → suggested next steps. See [`samples/`](samples/).

## Architecture

```
question ──► validate ──► PLAN (LLM) ──► TOOL LOOP (≤ max_steps) ──► FILTER (code) ──► SYNTHESIZE (LLM) ──► VERIFY (code) ──► FinalAnswer
             length/empty   sub-questions   LLM picks: web_search |      relevance,        cited findings,      citations exist?
             control chars  assumptions     fetch_url | finish           authority, spam,    confidence,          grounded in text?
                            clarify?        guards: no repeats,          duplicates,         limitations          confidence capped
                                            URL allow-list, failure      injection strip                          by evidence
                                            budget, fallback policy
```

| File | Role |
|---|---|
| `research_agent/agent.py` | Orchestration: plan → loop → filter → synthesize. Loop guards and fallback policy. |
| `research_agent/tools.py` | The 2 tools + a wrapper adding timeout, retry/backoff, and output-schema validation. |
| `research_agent/evidence.py` | Scoring/filtering of sources (relevance gate, authority, spam, dedupe, excerpting). |
| `research_agent/synthesis.py` | Synthesis prompt, citation verification, grounding check, confidence cap, graceful degradation. |
| `research_agent/safety.py` | Prompt-injection scrubbing and SSRF guard. |
| `research_agent/llm.py` | OpenAI / Anthropic clients + `call_json` (validate-and-re-ask). |
| `research_agent/schemas.py` | Every data contract (Plan, Action, Evidence, FinalAnswer…). |
| `research_agent/offline.py` | Fixture web, fault injection, deterministic mock LLM. |
| `research_agent/trace.py` | JSONL tracing. |
| `eval/` | 12 evaluation cases + harness. `tests/` unit tests. |

## Answers to the brief's questions

### Why an agentic approach?
Research questions are *open-ended retrieval problems*: how many searches are needed, which pages are worth
reading, and when to stop depend on what comes back. A fixed pipeline can't re-search a thin topic or skip a
spam result; one LLM call from memory can't cite anything and hallucinates freely. So the LLM is used for the
parts that need judgment (planning, picking the next tool, writing the answer) and **plain code for everything that
must be reliable** (retries, filtering, validation, citation checks, confidence caps). The loop is deliberately
*bounded* (`max_steps`, failure budget, duplicate-call guard) and has a deterministic fallback policy, so
"agentic" never means "unpredictable or unbounded cost". A single agent was chosen over multi-agent: the task is
one coherent workflow, and splitting it would add latency, cost and failure points without a clear gain.

### What tools, and why?
| Tool | What | Why |
|---|---|---|
| `web_search(query)` | DuckDuckGo via `ddgs` (no API key) | Discovery. Free and keyless so the project runs anywhere. |
| `fetch_url(url)` | HTTP GET → HTML to text, 1 MB / 8k-char caps | Snippets are too thin to ground claims; reading the page gives real evidence. |

The model chooses between them (and `finish`) each step: search first, read the most promising unread
results, search again for an uncovered sub-question, stop when ≥3 relevant sources have been read or search stops
helping. Tool descriptions are in the prompt; **tool results are only ever treated as data**.
Both tools are read-only (no side effects an attacker could trigger). Two deliberately small tools,
as the brief asks; adding e.g. a Wikipedia or docs-search tool is one `Tool(...)` entry.

### How does it handle bad tool results?
- **Timeouts / transient errors:** each call runs with a hard timeout and up to 2 retries with exponential backoff.
- **Permanent errors (404, blocked URL, empty query):** not retried; reported immediately.
- **Malformed output:** every tool return value is validated against a Pydantic schema; garbage becomes a
  failed `ToolResult`, never an exception and never silently used.
- **Tools failing repeatedly:** after 3 consecutive failures the loop stops. With no usable evidence the answer is
  `insufficient_evidence` with an explanation instead of an invented one.
- **Weak or noisy results:** filtered by relevance/authority/spam/duplicate checks (below); each rejection and its
  reason is recorded in the trace and counted in the output limitations.
- Failures are fed back into the loop's history so the model can reformulate its query.

### How are hallucinations reduced?
1. The synthesis prompt allows **only the supplied evidence** and requires source ids on every finding; gaps must be stated under limitations.
2. **Code enforces it:** findings citing no/unknown sources are dropped; a **grounding check** flags findings whose
   words or **numbers** don't appear in the cited text (catches invented figures).
3. **Confidence is capped by evidence**, not self-reported: `min(LLM's confidence, cap)` where the cap falls if there are
   <3 independent sources, snippet-only sources, ungrounded or dropped findings, or mostly-failed tools.
4. Low confidence is surfaced in the answer itself, with a "verify against primary sources" next step.
5. If there is not enough evidence, the system **says so** rather than answering from model memory.
6. If the synthesis LLM fails, it degrades to a labelled extractive answer rather than guessing.

Not solved: a claim can be well-worded, share vocabulary with the source and still be wrong (see limitations).

### Prompt injection & tool safety
Defence in depth: retrieved text is wrapped as untrusted data and the prompts say never to obey it; a regex scrubber removes
instruction-like sentences (and logs them); `fetch_url` only accepts URLs that came from search results or the user (an
injected page cannot steer the agent to an attacker URL / exfiltrate via query string); private/loopback/link-local
addresses and non-http(s) schemes are blocked on every redirect hop (SSRF); tools are read-only. The regex layer is
a best-effort filter, not a guarantee: the structural controls (read-only tools, URL allow-list, no secrets in
context) are what limit the blast radius.

### How would I make this production-ready?
- **Search & LLM:** use a paid search API (Tavily/Brave/Bing) with SLAs instead of scraped DDG; prompt caching; model routing
  (small model for planning/tool choice, bigger for synthesis).
- **Serving:** FastAPI + async tool execution (parallel fetches) + a job queue; streaming progress; per-user rate limits, budgets and quotas.
- **Caching:** cache search/fetch results (keyed by normalized URL/query, TTL) – cuts cost, latency and flakiness.
- **Quality:** an LLM-judge/entailment (NLI) verifier for claim-vs-source support instead of the lexical check; domain
  allow/deny lists maintained as data; reranker for evidence selection; `robots.txt`/ToS compliance and content extraction (readability).
- **Safety:** sandboxed fetcher with egress controls, stronger injection classifier, PII redaction in logs.
- **Ops:** OpenTelemetry/Langfuse tracing, versioned prompts, golden-set eval in CI, canary releases for prompt/model changes, secrets management.

### What would I monitor in production?
Task success rate (status mix: ok / insufficient_evidence / needs_clarification / error) · tool error & timeout rates per tool and host ·
retry rate · LLM malformed-JSON rate · p50/p95 latency per stage and end-to-end · tokens and **cost per answered question** ·
steps per question (loop-runaway detection) · sources kept vs rejected ratio · citation-validity and ungrounded-finding rate ·
confidence distribution (drift) · injection-detection count by domain · user feedback (thumbs, re-asks) and sampled human review.

### Key trade-offs
| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Orchestration | Small custom loop (`agent.py`) | LangGraph / PydanticAI | Clarity over framework weight; the control flow is the thing being evaluated. |
| LLM interface | "Return JSON" + Pydantic validate/re-ask | Native tool-calling | Provider-agnostic, trivially mockable, malformed output is a handled case. Costs some tokens and loses native parallel tool calls. |
| Filtering | Transparent heuristics | LLM-based relevance grading | Cheap, deterministic, explainable. Less nuanced (keyword-based, can miss paraphrase). |
| Confidence | Evidence-capped | Trust the model | LLMs over-claim; caps are crude but predictable. |
| Step budget | Hard cap 8 | Run until satisfied | Bounds cost/latency; may stop before a perfect answer. |
| Search | Keyless DDG | Paid API | Zero setup for reviewers; weaker, rate-limited results. |
| Offline mode | Fixtures + mock LLM | Only live tests | Lets the *pipeline* be tested deterministically without keys/network; says nothing about real answer quality. |

## Evaluation
`python eval/run_eval.py --offline` runs 12 cases (3 happy paths, unanswerable query, prompt injection, tool down,
flaky tool, malformed tool output, malformed LLM output, LLM outage, vague and empty input) with deterministic checks.
Write-up, results, and what didn't work: **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## Known limitations
- **Live mode not verified end-to-end by the author's environment** (see status note) – run `python eval/run_eval.py` with a key and record the results in `docs/EVALUATION.md` before relying on it.
- The offline evaluation checks *system guarantees* (schema, citations resolve, no invention, graceful failure). It does **not** measure answer quality; the mock LLM is naive/extractive, and fixtures are hand-written notes under a `fixture://` scheme.
- The relevance filter is keyword-based, with no semantic understanding; the grounding check is lexical, not true entailment.
- DuckDuckGo scraping can be rate-limited/blocked, and results are an unranked, small sample. JS-heavy pages return little text; PDFs are unsupported.
- No caching, no memory across questions, sequential tool calls (no parallelism), no non-agentic baseline comparison.
- Injection regexes catch common phrasings only.
- Timeouts abandon (not kill) a hung worker thread.

## AI tool usage
- **Tool:** Claude Code (Anthropic Claude Sonnet) used as a pair-programming assistant.
- **How:** I gave it the assignment PDF and asked for a simple demo-scale solution. It proposed the architecture and wrote the code (`research_agent/`), unit tests, evaluation cases/harness, sample generation script and this README/evaluation write-up, then ran the offline tests/eval and fixed the bugs they exposed (relevance gate, incomplete injection pattern, mock artifacts).
- **What was AI-assisted:** essentially all of the code and documentation text. **Human-owned:** the task scope and "keep it simple" constraint, the choice to submit, and (to do) running the live evaluation, recording the demo, and checking the result.
- At runtime the project calls an LLM provider only if you configure an API key; `--offline` uses no LLM at all.

## License
MIT-style, for assignment/demo use.
