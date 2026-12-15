"""Tools the agent can call + a wrapper that gives every tool timeout, retry and output validation.

Tool 1: web_search(query)  -> list[SearchHit]    (DuckDuckGo HTML page, no API key)
Tool 2: fetch_url(url)     -> Page               (HTTP GET + HTML -> plain text, SSRF-guarded)
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable
from urllib.parse import parse_qs, urljoin, urlparse

from pydantic import TypeAdapter, ValidationError

from .config import Config
from .safety import check_url
from .schemas import Page, SearchHit, ToolResult
from .trace import Tracer

MAX_BYTES = 1_000_000
MAX_TEXT_CHARS = 8_000
USER_AGENT = "ResearchAgent/0.1"
BROWSER_UA = "Mozilla/5.0"  # DuckDuckGo refuses unknown clients


class PermanentToolError(Exception):
    """Do not retry: retrying cannot help (bad args, blocked URL, 404...)."""


# ------------------------------------------------------------------ the tools
def web_search(query: str, max_results: int = 6, timeout: float = 15.0) -> list[dict]:
    import httpx
    from bs4 import BeautifulSoup

    if not query.strip():
        raise PermanentToolError("empty query")
    r = httpx.post("https://html.duckduckgo.com/html/", data={"q": query}, headers={"User-Agent": BROWSER_UA}, timeout=timeout)
    r.raise_for_status()
    hits = []
    for res in BeautifulSoup(r.text, "html.parser").select("div.result"):
        a = res.select_one("a.result__a")
        if not a:
            continue
        url = a.get("href", "")
        if "uddg=" in url:  # DuckDuckGo sometimes wraps the real link in a redirect
            url = parse_qs(urlparse(url).query).get("uddg", [""])[0]
        if not url.startswith("http"):
            continue
        snippet = res.select_one(".result__snippet")
        hits.append({"title": " ".join(a.get_text().split()), "url": url,
                     "snippet": " ".join(snippet.get_text().split()) if snippet else ""})
    return hits[:max_results]


def fetch_url(url: str, timeout: float = 15.0) -> dict:
    import httpx
    from bs4 import BeautifulSoup

    for _ in range(4):  # follow up to 3 redirects manually so every hop is SSRF-checked
        if (err := check_url(url)) is not None:
            raise PermanentToolError(err)
        with httpx.Client(timeout=timeout, headers={"User-Agent": USER_AGENT}) as c:
            r = c.get(url, follow_redirects=False)
        if r.is_redirect and r.headers.get("location"):
            url = urljoin(url, r.headers["location"])
            continue
        break
    else:
        raise PermanentToolError("too many redirects")
    if 400 <= r.status_code < 500 and r.status_code != 429:
        raise PermanentToolError(f"HTTP {r.status_code}")
    r.raise_for_status()  # 5xx / 429 -> retryable
    ctype = r.headers.get("content-type", "")
    if "html" not in ctype and "text" not in ctype:
        raise PermanentToolError(f"unsupported content-type '{ctype}'")
    soup = BeautifulSoup(r.content[:MAX_BYTES], "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        t.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = " ".join(soup.get_text(" ", strip=True).split())[:MAX_TEXT_CHARS]
    return {"url": url, "title": title, "text": text}


# ------------------------------------------------------ the reliability wrapper
class Tool:
    def __init__(self, name: str, fn: Callable[..., Any], out_type: Any, description: str, arg: str):
        self.name, self.fn, self.description, self.arg = name, fn, description, arg
        self._adapter = TypeAdapter(out_type)

    def run(self, args: dict[str, str], cfg: Config, tracer: Tracer) -> ToolResult:
        """Run with a hard timeout, retries with backoff, and output-schema validation.

        Never raises: failures come back as ToolResult(ok=False) so the agent can adapt.
        """
        t0, last = time.time(), "unknown error"
        value = args.get(self.arg, "")
        for attempt in range(1, cfg.tool_retries + 2):
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                fut = pool.submit(self.fn, value, timeout=cfg.tool_timeout_s)
                raw = fut.result(timeout=cfg.tool_timeout_s + 2)
                data = self._adapter.validate_python(raw)  # malformed tool output -> ValidationError
                return ToolResult(ok=True, tool=self.name, data=data, elapsed_s=time.time() - t0, attempts=attempt)
            except PermanentToolError as e:
                last = f"permanent: {e}"
                break
            except FutureTimeout:
                last = f"timeout after {cfg.tool_timeout_s}s"
            except ValidationError as e:
                last = f"malformed tool output: {str(e)[:150]}"
                break  # same input will give the same garbage
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:150]}"
            finally:
                pool.shutdown(wait=False)  # don't block on a hung worker thread
            tracer.log("tool_retry", tool=self.name, attempt=attempt, error=last)
            if attempt <= cfg.tool_retries:
                time.sleep(min(0.5 * 2 ** (attempt - 1), 4))
        return ToolResult(ok=False, tool=self.name, error=last, elapsed_s=time.time() - t0, attempts=attempt)


def default_tools() -> dict[str, Tool]:
    return {
        "web_search": Tool(
            "web_search", web_search, list[SearchHit],
            "Search the web. Args: {\"query\": \"...\"}. Use first, and to look for missing angles.",
            arg="query",
        ),
        "fetch_url": Tool(
            "fetch_url", fetch_url, Page,
            "Read one page in full. Args: {\"url\": \"...\"}. Only URLs returned by web_search are allowed.",
            arg="url",
        ),
    }
