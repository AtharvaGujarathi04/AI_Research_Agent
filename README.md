# AI Research Agent

You ask a research question. The agent makes a plan, searches the web, reads pages, throws out weak or unsafe
sources, and writes an answer with citations, a confidence level, its limitations and suggested next steps.

```
python -m research_agent "Compare the top 3 open-source vector databases for a startup building RAG products."
```

## Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Try it without any key. Offline mode uses a few built-in pages and a fake model, so it only shows how the pipeline behaves:

```bash
python -m research_agent --offline "Compare different approaches to adding memory in an AI support agent."
```

For real answers, create a `.env` file with a key:

```
GROQ_API_KEY=your-key
```

`OPENAI_API_KEY` works too. Then run:

```bash
python -m research_agent "Research the pros and cons of a multi-agent architecture for customer support." -v
```

To use it in a browser instead, run `python -m research_agent.web` and open http://localhost:8000 (add `--offline` to skip the API key).

Options: `--json` for structured output, `-v` to print the trace as it runs, `--max-steps N`,
`--provider groq|openai`, and `--model NAME` (or set `RESEARCH_MODEL`). Each run saves a JSONL trace in `runs/`.

## How it works

1. **Plan.** The model breaks the question into sub-questions and notes its assumptions. Vague questions get a clarifying question back.
2. **Search and read.** In a loop of at most 8 steps, the model picks `web_search` or `fetch_url`. Repeated calls are blocked, and the loop stops if tools keep failing.
3. **Filter.** Code scores every source for relevance, authority and spam, removes duplicates, and strips text that tries to give the model instructions.
4. **Write.** The model writes findings that cite sources by id.
5. **Check.** Code verifies that each citation exists and that the claim appears in the source. Confidence is capped by how much evidence there is.

If something goes wrong (a tool is down, the model returns broken JSON, nothing relevant is found), the agent says so and returns an honest low-confidence answer instead of inventing one.

| File | What it does |
|---|---|
| `research_agent/agent.py` | The plan, tool loop and synthesis steps |
| `research_agent/tools.py` | `web_search` and `fetch_url`, with timeouts, retries and output validation |
| `research_agent/evidence.py` | Source scoring and filtering |
| `research_agent/synthesis.py` | The answer prompt and the citation and grounding checks |
| `research_agent/safety.py` | Prompt-injection cleanup and a guard against fetching internal addresses |
| `research_agent/llm.py` | OpenAI and Groq clients, plus JSON validation with re-asking |
| `research_agent/web.py` | A small local web page for asking questions |
| `research_agent/offline.py` | Built-in pages, fault injection and the fake model for offline mode |
| `eval/` | 12 evaluation cases and a script to run them |
| `tests/` | Unit tests |

## Tests and evaluation

```bash
pytest -q
python eval/run_eval.py --offline
```

The evaluation covers normal questions, a question with no good sources, a page with an injected instruction,
a search tool that is down or flaky, malformed tool output, malformed model output, a model outage, a vague
question and an empty one. The checks are about behavior (valid structure, real citations, no made-up facts,
graceful failure), not about how good the answers are. Those cases run offline only.

## Limits

- Relevance is judged by keyword overlap, and the grounding check compares words, so neither understands meaning.
- Search scrapes DuckDuckGo's HTML page, which can be rate-limited or blocked. Pages that need JavaScript return little text, and PDFs are not supported.
- No caching, no memory between questions, and tools run one at a time.
- Injection cleanup only catches common phrasings. The read-only tools and the URL checks do more of the protecting.
- A timed-out tool call is abandoned, not killed.

## Ideas for later

A paid search API, caching, parallel fetching, a model-based check that sources really support each claim,
and a larger set of test questions with known answers.
