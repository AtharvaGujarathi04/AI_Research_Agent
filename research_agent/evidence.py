"""Evidence store: collects what tools return, then filters noisy / weak / unsafe material.

The filter is deliberately a transparent heuristic (not another LLM call) so it is cheap,
deterministic and easy to explain:

    score = 0.6 * relevance + 0.4 * authority      (x0.85 if only a search snippet, x0.7 if injection found)

Sources below `min_evidence_score`, duplicates, spam and mostly-injected pages are dropped,
and every rejection is recorded with a reason so it shows up in the trace and the output.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .config import Config
from .safety import find_injection, neutralize
from .schemas import Evidence, Page, SearchHit
from .trace import Tracer

STOPWORDS = set(
    "a an and are as at be but by can for from has have how i in is it its of on or our that the their "
    "them there these they this to was we what when which who why will with you your do does did top best "
    "compare comparing comparison find research pros cons different approaches using use used startup "
    "startups building summarize give me about vs versus between over into than then more most some any "
    "should would could one two three four five".split()
)
HIGH_AUTHORITY_HOSTS = ("github.com", "arxiv.org", "wikipedia.org", "readthedocs.io", "docs.python.org")
LOW_AUTHORITY_HOSTS = ("pinterest.", "quora.com", "facebook.com", "instagram.com", "tiktok.com", "twitter.com", "x.com")
SPAM_PHRASES = ("click here", "buy now", "limited offer", "act now", "subscribe now", "affiliate", "!!!", "100% free", "best deals")


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w  # databases -> database


def keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-\+]*", text.lower())
    return {_stem(w) for w in words if len(w) > 2 and w not in STOPWORDS}


def normalize_url(url: str) -> str:
    p = urlparse(url.strip())
    q = [(k, v) for k, v in parse_qsl(p.query) if not k.startswith("utm_")]
    return urlunparse((p.scheme, p.netloc.lower(), p.path.rstrip("/"), "", urlencode(q), ""))


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


def source_key(url: str) -> str:
    """Independence key: host, except on code-hosting sites where each org/repo is its own source."""
    p = urlparse(url)
    host = host_of(url)
    if host in ("github.com", "gitlab.com"):
        return host + "/" + "/".join(p.path.strip("/").split("/")[:2])
    return host


def authority(url: str) -> float:
    h = host_of(url)
    if h.startswith("docs.") or h.endswith((".edu", ".gov", ".gov.in", ".ac.in")) or any(h.endswith(x) for x in HIGH_AUTHORITY_HOSTS):
        return 1.0
    if any(x in h for x in LOW_AUTHORITY_HOSTS):
        return 0.3
    return 0.6


def relevance(q_kw: set[str], title: str, text: str) -> float:
    """Share of question keywords the page contains (0..1). One shared word is never enough."""
    if not q_kw:
        return 0.5
    doc = keywords(title) | keywords(text)
    matched = len(q_kw & doc)
    if matched < min(2, len(q_kw)):
        return min(0.2, matched / len(q_kw))
    title_bonus = 0.1 if q_kw & keywords(title) else 0.0
    return min(1.0, matched / len(q_kw) + title_bonus)


def spam_signals(text: str) -> int:
    t = text.lower()
    return sum(t.count(p) for p in SPAM_PHRASES)


def best_excerpt(text: str, q_kw: set[str], budget: int) -> str:
    """Keep the sentences most related to the question, in their original order."""
    if len(text) <= budget:
        return text
    sents = re.split(r"(?<=[.!?])\s+", text)
    ranked = sorted(range(len(sents)), key=lambda i: -len(q_kw & keywords(sents[i])))
    keep, used = set(), 0
    for i in ranked:
        if used + len(sents[i]) > budget:
            continue
        keep.add(i)
        used += len(sents[i]) + 1
    return " ".join(sents[i] for i in sorted(keep))


class EvidenceStore:
    def __init__(self, question: str, cfg: Config, tracer: Tracer, extra_terms: str = ""):
        self.cfg, self.tracer = cfg, tracer
        self.q_kw = keywords(question + " " + extra_terms)
        self.items: dict[str, dict] = {}  # normalized url -> raw candidate
        self.rejected: list[dict] = []
        self.injection_hits = 0

    # ---- intake
    def add_hits(self, hits: list[SearchHit]) -> None:
        for h in hits:
            key = normalize_url(h.url)
            if key and key not in self.items:
                self.items[key] = {"url": h.url, "title": h.title, "text": h.snippet, "fetched": False, "attempted": False}

    def add_page(self, page: Page) -> None:
        key = normalize_url(page.url)
        cur = self.items.setdefault(key, {"url": page.url, "title": page.title, "fetched": False, "attempted": True, "text": ""})
        cur.update(title=page.title or cur["title"], text=page.text, fetched=True, attempted=True)

    def mark_attempted(self, url: str) -> None:
        if (it := self.items.get(normalize_url(url))) is not None:
            it["attempted"] = True

    def known_urls(self) -> set[str]:
        return set(self.items)

    def has_url(self, url: str) -> bool:
        return normalize_url(url) in self.items

    # ---- scoring
    def _score(self, it: dict) -> tuple[float, list[str]]:
        flags: list[str] = []
        rel = relevance(self.q_kw, it["title"], it["text"])
        if rel < self.cfg.min_relevance:
            flags.append(f"irrelevant(rel={rel:.2f})")  # authority must never rescue an off-topic page
        auth = authority(it["url"])
        score = 0.6 * rel + 0.4 * auth
        if rel < self.cfg.min_relevance:
            score = min(score, self.cfg.min_evidence_score - 0.01)
        if spam_signals(it["title"] + " " + it["text"]) >= 2:
            flags.append("spammy")
            score -= 0.3
        if len(it["text"]) < 80:
            flags.append("very_short")
            score -= 0.15
        if not it["fetched"]:
            flags.append("snippet_only")
            score *= 0.85
        return max(0.0, min(1.0, score)), flags

    def candidates_for_prompt(self, limit: int = 8) -> list[dict]:
        """Unfetched search hits, best first, with injection phrases stripped (they go into a prompt)."""
        out = []
        for it in self.items.values():
            if it["attempted"]:
                continue
            s, _ = self._score(it)
            snippet, _ = neutralize(it["text"])
            title, _ = neutralize(it["title"])
            out.append({"url": it["url"], "title": title[:120], "snippet": snippet[:200], "score": round(s, 2)})
        return sorted(out, key=lambda c: -c["score"])[:limit]

    # ---- filtering
    def finalize(self) -> list[Evidence]:
        kept: list[tuple[float, dict, list[str]]] = []
        seen_text: dict[str, int] = {}
        for it in self.items.values():
            if not it["fetched"] and not it["text"]:
                continue
            score, flags = self._score(it)
            text = it["text"]

            hits = find_injection(text + " " + it["title"])
            if hits:
                self.injection_hits += len(hits)
                text, removed = neutralize(text)
                n_sent = max(1, len(re.split(r"(?<=[.!?])\s+", it["text"])))
                flags.append(f"injection_removed:{removed}")
                score *= 0.7
                self.tracer.log("injection_detected", url=it["url"], phrases=hits[:3], removed=removed)
                if removed / n_sent > 0.5:
                    self._reject(it, "mostly prompt-injection content")
                    continue
                it = {**it, "text": text}

            if score < self.cfg.min_evidence_score:
                self._reject(it, f"low score {score:.2f} ({', '.join(flags) or 'low relevance/authority'})")
                continue
            sig = re.sub(r"\W+", " ", it["text"].lower())[:200]
            if sig in seen_text:  # near-duplicate (syndicated / mirrored content): keep the better one
                other = kept[seen_text[sig]]
                if score > other[0]:
                    self._reject(other[1], "duplicate of a better source")
                    kept[seen_text[sig]] = (score, it, flags)
                else:
                    self._reject(it, "duplicate content")
                continue
            seen_text[sig] = len(kept)
            kept.append((score, it, flags))

        kept.sort(key=lambda k: -k[0])
        evidence: list[Evidence] = []
        for i, (score, it, flags) in enumerate(kept[: self.cfg.max_evidence], 1):
            evidence.append(
                Evidence(
                    id=f"S{i}", url=it["url"], title=it["title"] or host_of(it["url"]),
                    text=best_excerpt(it["text"], self.q_kw, self.cfg.max_chars_per_source),
                    fetched=it["fetched"], score=round(score, 2), flags=flags,
                )
            )
        for _, it, _ in kept[self.cfg.max_evidence :]:
            self._reject(it, "over source budget")
        self.tracer.log("evidence", kept=[e.url for e in evidence], rejected=self.rejected)
        return evidence

    def _reject(self, it: dict, reason: str) -> None:
        self.rejected.append({"url": it["url"], "reason": reason})
