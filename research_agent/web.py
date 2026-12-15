"""Tiny local web page: python -m research_agent.web [--offline] [--port 8000]"""
import argparse
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from .cli import build_agent, load_dotenv
from .render import to_markdown

PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Research Agent</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:50rem;margin:2rem auto;padding:0 1rem}}
input{{width:100%;padding:.6rem;font:inherit;box-sizing:border-box}}button{{margin-top:.5rem;padding:.5rem 1rem;font:inherit}}
pre{{white-space:pre-wrap;background:#f4f4f4;padding:1rem;border-radius:6px}}</style>
<h1>Research Agent</h1>
<form method="post" onsubmit="this.querySelector('button').textContent='Researching...'">
<input name="q" placeholder="Ask a research question" value="{q}" required maxlength="500" autofocus>
<button>Research</button></form>{out}"""


def make_handler(offline: bool):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, q: str = "", out: str = "") -> None:
            body = PAGE.format(q=html.escape(q, quote=True), out=out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            q = parse_qs(self.rfile.read(n).decode()).get("q", [""])[0].strip()
            answer = build_agent(offline, persist_trace=False).run(q)
            self._send(q, f"<pre>{html.escape(to_markdown(answer))}</pre>")

    return Handler


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    load_dotenv()
    print(f"Open http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.offline)).serve_forever()
