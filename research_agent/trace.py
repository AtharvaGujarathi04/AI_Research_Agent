"""Minimal tracing: every event goes to a JSONL file (one per run) and optionally to stderr.

In production this would be OpenTelemetry/Langfuse; the event shape is the same idea.
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, runs_dir: str = "runs", verbose: bool = False, persist: bool = True):
        self.run_id = uuid.uuid4().hex[:8]
        self.verbose = verbose
        self.t0 = time.time()
        self.events: list[dict[str, Any]] = []
        self.path: Path | None = None
        if persist:
            Path(runs_dir).mkdir(parents=True, exist_ok=True)
            self.path = Path(runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.run_id}.jsonl"

    def log(self, kind: str, **fields: Any) -> None:
        ev = {"t": round(time.time() - self.t0, 3), "run_id": self.run_id, "kind": kind, **fields}
        self.events.append(ev)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(ev, default=str) + "\n")
        if self.verbose:
            brief = {k: (str(v)[:140]) for k, v in fields.items()}
            print(f"[{ev['t']:6.2f}s] {kind:<14} {brief}", file=sys.stderr)

    def count(self, kind: str) -> int:
        return sum(1 for e in self.events if e["kind"] == kind)
