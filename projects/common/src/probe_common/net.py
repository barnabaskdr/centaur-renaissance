"""One HTTP client for research code: a shared User-Agent, a timeout and redirects followed.
Retries and rate limits stay with the caller, since each source wants its own (iNaturalist's pause, MediaWiki's maxlag).
Named net, not http, so it never shadows the stdlib package httpx imports.
"""

import httpx

USER_AGENT = "centaur-renaissance-research"
TIMEOUT_S = 30


def client(*, timeout: float = TIMEOUT_S, headers: dict[str, str] | None = None) -> httpx.Client:
    """Return an httpx.Client with research's defaults, HEADERS merged over the User-Agent."""
    return httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT, **(headers or {})})
