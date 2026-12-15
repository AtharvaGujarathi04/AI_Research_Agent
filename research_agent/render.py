"""Render a FinalAnswer as Markdown, in the exact section order the brief asks for."""
from .schemas import FinalAnswer


def to_markdown(a: FinalAnswer) -> str:
    L: list[str] = [f"## User question\n{a.question}\n"]
    L.append(f"## Short answer\n{a.short_answer}\n")
    L.append("## Key findings")
    if a.key_findings:
        for f in a.key_findings:
            flag = "" if f.grounded else " ⚠️ *weakly grounded*"
            L.append(f"- {f.claim} [{', '.join(f.source_ids)}]{flag}")
    else:
        L.append("_No verified findings._")
    L.append("\n## Sources used")
    if a.sources:
        for s in a.sources:
            kind = "full page" if s.fetched else "search snippet"
            L.append(f"- [{s.id}] {s.title} — {s.url} (quality {s.score:.2f}, {kind})")
    else:
        L.append("_None._")
    L.append(f"\n## Confidence level\n**{a.confidence.upper()}** — {a.confidence_reason}\n")
    L.append("## Limitations and assumptions")
    L += [f"- {x}" for x in a.limitations] + [f"- *Assumption:* {x}" for x in a.assumptions]
    if not a.limitations and not a.assumptions:
        L.append("_None stated._")
    L.append("\n## Suggested next steps")
    L += [f"- {x}" for x in a.next_steps] or ["_None._"]
    m = a.meta
    L.append(
        f"\n---\n_status: {a.status} · mode: {m.get('mode')} · model: {m.get('model')} · "
        f"tool calls: {m.get('tool_calls', 0)} (failed: {m.get('tool_failures', 0)}) · llm calls: {m.get('llm_calls')} · "
        f"{m.get('elapsed_s')}s · run: {m.get('run_id')}_"
    )
    return "\n".join(L)
