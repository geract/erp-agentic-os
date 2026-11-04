import sys

import httpx


def search(query: str, limit: int = 5) -> list[dict]:
    """API docs and the like; shaped like corpus passages so the critic grades them the same way."""
    from ddgs import DDGS
    try:
        hits = DDGS().text(query, max_results=limit) or []
    except (httpx.HTTPError, OSError) as exc:  # network or provider errors: the researcher reports nothing found, not a crash
        # A bare `except Exception` here swallowed KeyError and TypeError from the comprehension
        # below too, so a bug in this function was indistinguishable from an empty web.
        print(f"web search failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []
    return [{"id": f"web:{h['href']}", "source": h["href"], "kind": "web", "page": None,
             "content": f"{h['title']}: {h['body']}"} for h in hits]
