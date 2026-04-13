"""
Web search via DuckDuckGo HTML scraping — no API key, pure requests.
Also includes a financial page fetcher for retrieving article content.
"""

import re
import time
import urllib.parse
import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT = 8


def search_web(query: str, max_results: int = 5) -> list:
    """
    Scrape DuckDuckGo HTML results for a query.
    Returns a list of {"title": ..., "snippet": ..., "url": ...} dicts.
    """
    url = "https://html.duckduckgo.com/html/"
    params = {"q": query, "kl": "us-en"}

    try:
        resp = requests.post(url, data=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
    except Exception as e:
        return [{"error": f"Search failed: {e}"}]

    soup    = BeautifulSoup(resp.text, "html.parser")
    results = []

    for div in soup.find_all("div", class_="result"):
        title_tag   = div.find("a", class_="result__a")
        snippet_tag = div.find("a", class_="result__snippet")
        if not title_tag:
            continue

        title   = title_tag.get_text(strip=True)
        snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
        # DuckDuckGo redirect URL → extract real URL
        href = title_tag.get("href", "")
        real_url = _extract_url(href)

        if title:
            results.append({
                "title":   title,
                "snippet": snippet,
                "url":     real_url,
            })
        if len(results) >= max_results:
            break

    return results


def fetch_page_text(url: str, max_chars: int = 2000) -> str:
    """
    Fetch a web page and extract readable text (strips HTML).
    Returns up to max_chars characters of content.
    """
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove navigation, scripts, styles
        for tag in soup(["script", "style", "nav", "header",
                          "footer", "aside", "form"]):
            tag.decompose()

        # Extract paragraph text
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(p for p in paragraphs if len(p) > 40)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception as e:
        return f"[Could not fetch page: {e}]"


def search_and_summarize(query: str, max_results: int = 4) -> str:
    """
    Search for query and return a formatted string of results
    suitable for injecting as context into the LLM.
    """
    results = search_web(query, max_results=max_results)

    if not results or "error" in results[0]:
        return "[No search results found]"

    parts = [f"Web search results for: {query}\n"]
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] {r['title']}\n"
            f"    {r['snippet']}\n"
        )
    return "\n".join(parts)


def _extract_url(href: str) -> str:
    """Pull the real URL out of a DuckDuckGo redirect link."""
    if "uddg=" in href:
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        uddg   = parsed.get("uddg", [""])[0]
        if uddg:
            return urllib.parse.unquote(uddg)
    return href
