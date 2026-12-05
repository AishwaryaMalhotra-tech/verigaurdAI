"""Fetch a reference text from Wikipedia for one claim (used by the 'no reference' mode).

For a claim we search Wikipedia, take the intro of the top articles, and use that text as the
reference. Nothing is faked: if Wikipedia cannot be reached we raise WikiError.
"""
import re
from typing import List, Optional

import httpx

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia's API policy requires a descriptive User-Agent with a contact URL or email.
HEADERS = {
    "User-Agent": (
        "VeriGuardAI/1.1 (https://github.com/AishwaryaMalhotra-tech/verigaurdAI; "
        "student hallucination-checker project) httpx"
    ),
    "Accept": "application/json",
}
TOP_ARTICLES = 2
MAX_CHARS = 6000  # cap on the reference text built from the articles
TIMEOUT_SECONDS = 10.0


_SUBJECT_RE = re.compile(
    r"^(?P<s>.+?)\s+(?:is|was|are|were|has|have|had|can|will|became|stands|stood|lies|sits|"
    r"contains|includes|serves|remains|born|located|founded|built)\b",
    re.IGNORECASE,
)
_PRONOUN_RE = re.compile(r"^(?:It|He|She|They)\s+", re.IGNORECASE)
_POSSESSIVE_RE = re.compile(r"^(?:Its|His|Her|Their)\s+", re.IGNORECASE)


def topic_subject(sentence: str) -> Optional[str]:
    """The subject of a sentence like 'The Eiffel Tower is in Paris.' -> 'The Eiffel Tower'."""
    m = _SUBJECT_RE.match(sentence.strip())
    if not m:
        return None
    subject = m.group("s").strip()
    return subject if 1 <= len(subject.split()) <= 8 else None


def resolve_pronoun(claim: str, topic_sentence: str) -> str:
    """Replace a leading pronoun with the subject of the answer's first sentence.

    'It was designed by X.' + topic 'The Eiffel Tower is in Paris.' ->
    'The Eiffel Tower was designed by X.' Searching/judging the pronoun alone finds the wrong page.
    """
    if claim.strip() == topic_sentence.strip():
        return claim
    subject = topic_subject(topic_sentence)
    if not subject:
        return claim
    m = _PRONOUN_RE.match(claim)
    if m:
        return f"{subject} {claim[m.end():]}"
    m = _POSSESSIVE_RE.match(claim)
    if m:
        return f"{subject}'s {claim[m.end():]}"
    return claim


class WikiError(Exception):
    """Wikipedia could not be reached or returned something unusable."""


def _search(query: str) -> dict:
    """One Wikipedia API call: search + plain-text intro of each hit. Returns raw JSON."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query[:300],
        "gsrlimit": TOP_ARTICLES,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": "max",
        "redirects": 1,
    }
    try:
        r = httpx.get(API_URL, params=params, headers=HEADERS, timeout=TIMEOUT_SECONDS)
        r.raise_for_status()
        return r.json()
    except Exception as e:  # network error, timeout, bad status, bad JSON
        raise WikiError(f"{type(e).__name__}: {e}") from e


def parse_pages(data: dict) -> List[dict]:
    """Turn the raw API JSON into [{title, url, extract}], best search hit first, empty ones dropped."""
    pages = (data.get("query") or {}).get("pages") or {}
    ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
    out = []
    for p in ordered:
        extract = (p.get("extract") or "").strip()
        title = p.get("title") or ""
        if extract and title:
            out.append({
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                "extract": extract,
            })
    return out


def fetch_reference(claim: str) -> dict:
    """Return {"text": reference text, "sources": [{title, url}]} for one claim."""
    pages = parse_pages(_search(claim))
    parts, sources, used = [], [], 0
    for p in pages:
        if used >= MAX_CHARS:
            break
        chunk = p["extract"][: MAX_CHARS - used]
        parts.append(chunk)
        used += len(chunk)
        sources.append({"title": p["title"], "url": p["url"]})
    return {"text": "\n".join(parts), "sources": sources}
