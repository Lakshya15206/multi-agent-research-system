import os
import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def _run_search(query: str, max_results: int = 5):
    """Internal helper: hits Tavily and returns structured results."""
    return tavily_client.search(
        query=query,
        max_results=max_results,
        search_depth="advanced"
    ).get("results", [])


def search_web(query: str, max_results: int = 5):
    """
    Plain (non-agent) search function for direct pipeline use.
    Returns a list of dicts: [{"title", "url", "content"}, ...]
    Use this when you want guaranteed, deterministic search execution
    rather than relying on an LLM agent to decide to call a tool.
    """
    try:
        return _run_search(query, max_results)
    except Exception as e:
        print(f"    [search error] {e}")
        return []


@tool
def web_search(query: str) -> str:
    """
    Search the live web for a given query and return the top results
    as a formatted string of titles, URLs, and short snippets.

    Use this to find relevant, up-to-date sources on a topic before
    reading them in full.
    """
    print(f"    [tool call] web_search(query={query!r})")
    entries = search_web(query)

    if not entries:
        return f"No results found for query: {query}"

    formatted = []
    for i, entry in enumerate(entries, start=1):
        title = entry.get("title", "Untitled")
        url = entry.get("url", "")
        snippet = entry.get("content", "")[:300]
        formatted.append(f"{i}. {title}\nURL: {url}\nSnippet: {snippet}\n")

    return "\n".join(formatted)


def scrape(url: str) -> str:
    """
    Plain (non-agent) scrape function for direct pipeline use.
    Fetches a URL and returns cleaned text, or an error string on failure.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }

    try:
        print(f"    [tool call] scrape_url(url={url!r})")
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return f"Could not fetch {url}: {e}"

    soup = BeautifulSoup(response.text, "lxml")

    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    text = " ".join(text.split())

    max_chars = 6000
    if len(text) > max_chars:
        text = text[:max_chars] + "... [truncated]"

    if not text:
        return f"No readable text content found at {url}"

    return text


@tool
def scrape_url(url: str) -> str:
    """
    Fetch a webpage at the given URL and return its main readable
    text content, stripped of HTML, scripts, and styling.

    Use this to read the full content of a source found via web_search.
    """
    return scrape(url)