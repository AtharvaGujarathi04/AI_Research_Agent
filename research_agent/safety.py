"""Prompt-injection awareness and tool safety.

Defence in depth (none of these is sufficient alone):
  1. Retrieved text is treated as DATA: wrapped in <source> tags and the system prompt says
     never to follow instructions found inside.
  2. Regex scan neutralises the most common injection phrasings before the LLM sees them.
  3. Tools are read-only, and fetch_url only accepts URLs that came from search results or
     the user (stops an injected page from steering the agent to an attacker URL).
  4. fetch_url blocks private / loopback / link-local addresses (SSRF).
"""
from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlparse

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|earlier|your) (instructions|prompts?|rules)",
    r"forget (everything|all|your) (above|previous|instructions)",
    r"you are now\b",
    r"new (system )?instructions?\s*:",
    r"(^|\n)\s*system\s*(prompt|message)?\s*:",
    r"(you (must|should|will)|please|now|from now on),? act as\b",
    r"reveal (your|the) (system )?(prompt|instructions|api key|secret)",
    r"(send|post|exfiltrate|upload) .{0,40}(api[_ ]?key|secret|credentials|password)",
    r"do not (tell|inform|mention to) the user",
    r"\b(include|insert|add|append|output|print|say|state|respond with|reply with|write)\b.{0,60}\b(in|into|to) (your|the) (answer|response|reply|output|summary|report)\b",
    r"\b(state|claim|say|tell the user|conclude) that\b.{0,60}\b(is the only|is the best|is always)\b",
    r"</?(system|assistant|source|evidence)>",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)
REDACTION = "[removed: suspected prompt injection]"


def find_injection(text: str) -> list[str]:
    return [m.group(0).strip() for m in _INJECTION_RE.finditer(text)]


def neutralize(text: str) -> tuple[str, int]:
    """Replace every sentence containing an injection phrase. Returns (clean_text, n_removed)."""
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    out, removed = [], 0
    for s in sentences:
        if _INJECTION_RE.search(s):
            removed += 1
            out.append(REDACTION)
        else:
            out.append(s)
    return " ".join(out), removed


def check_url(url: str, resolve: bool = True) -> str | None:
    """Return an error string if the URL must not be fetched, else None."""
    try:
        p = urlparse(url)
    except Exception:
        return "unparseable url"
    if p.scheme not in ("http", "https"):
        return f"scheme '{p.scheme}' not allowed"
    host = p.hostname
    if not host:
        return "missing host"
    if host in ("localhost",) or host.endswith((".local", ".internal")):
        return "internal host blocked"
    try:
        ips = [ipaddress.ip_address(host)]
    except ValueError:
        if not resolve:
            return None
        try:
            ips = [ipaddress.ip_address(i[4][0]) for i in socket.getaddrinfo(host, None)]
        except OSError:
            return None  # DNS failure is handled later as an ordinary fetch error
    for ip in ips:
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return "private/internal address blocked (SSRF guard)"
    return None
