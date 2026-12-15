"""Regenerate samples/*.md from eval cases (offline mode). Usage: python eval/make_samples.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import build  # noqa: E402

from research_agent.render import to_markdown  # noqa: E402

PICK = {"happy_vector_db": "sample_1_happy_path", "prompt_injection": "sample_2_prompt_injection",
        "search_tool_down": "sample_3_tool_failure"}
cases = {c["id"]: c for c in json.loads((Path(__file__).parent / "cases.json").read_text())}
out = Path(__file__).resolve().parent.parent / "samples"
out.mkdir(exist_ok=True)
for cid, name in PICK.items():
    c = cases[cid]
    agent = build(c, offline=True, provider="auto")
    agent.tracer.persist = False
    ans = agent.run(c["query"])
    header = (f"> **Offline-mode sample** (fixture pages + mock LLM) — scenario: *{c['kind']}*. "
              f"Demonstrates system behaviour, not real research quality.\n\n")
    (out / f"{name}.md").write_text(header + to_markdown(ans) + "\n")
    (out / f"{name}.json").write_text(ans.model_dump_json(indent=2) + "\n")
    print("wrote", name, ans.status, ans.confidence)
