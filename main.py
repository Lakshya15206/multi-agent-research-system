import re
import sys
import io

# Ensure UTF-8 output on Windows so emoji/special chars don't crash the console
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from agents import writer_chain, critic_chain
from tools import search_web, scrape


MAX_REVISIONS = 2
SCORE_THRESHOLD = 7
SOURCES_PER_TOPIC = 5


def extract_score(critic_feedback: str) -> int:
    """
    Pulls the numeric score out of the critic's response,
    e.g. 'Score: 6/10' -> 6. Defaults to 0 if not found,
    which forces a revision rather than silently passing.
    """
    match = re.search(r"Score:\s*(\d+)\s*/\s*10", critic_feedback)
    return int(match.group(1)) if match else 0


def gather_research(topic: str) -> str:
    """
    Search + scrape deterministically. No LLM agent decides whether
    to call these tools -- search and scrape always run, guaranteeing
    the Writer gets real, grounded content instead of relying on a
    model to remember to look things up.
    """
    print(f"\n[1/4] Searching the web for: {topic}")
    results = search_web(topic, max_results=SOURCES_PER_TOPIC)

    if not results:
        print("No search results found.")
        return ""

    print(f"Found {len(results)} sources:")
    for r in results:
        print(f"  - {r.get('title', 'Untitled')} ({r.get('url', 'no url')})")

    print("\n[2/4] Reading and extracting content from sources")
    research_notes = []
    for r in results:
        title = r.get("title", "Untitled")
        url = r.get("url", "")

        if not url:
            continue

        content = scrape(url)

        research_notes.append(
            f"Source: {title}\nURL: {url}\nContent:\n{content}\n"
            + ("-" * 40)
        )

    return "\n\n".join(research_notes)


def run_research(topic: str) -> str:
    research_notes = gather_research(topic)

    if not research_notes:
        return (
            "Could not gather any research for this topic. "
            "Check your TAVILY_API_KEY and internet connection."
        )

    print("\n[3/4] Writing the report")
    report = writer_chain.invoke({"topic": topic, "research": research_notes})

    print("\n[4/4] Critic review + revision loop")
    for attempt in range(1, MAX_REVISIONS + 1):
        feedback = critic_chain.invoke({"report": report})
        score = extract_score(feedback)
        print(f"Revision {attempt} — Critic score: {score}/10")
        print(feedback)

        if score >= SCORE_THRESHOLD:
            print("Report accepted.")
            break

        if attempt == MAX_REVISIONS:
            print("Max revisions reached. Returning latest draft.")
            break

        print("Score below threshold — sending back to Writer for revision.")
        revision_prompt = f"""
{research_notes}

---
Revise the report to address this critique. Keep the same structure
(Introduction, Key Findings, Conclusion, Sources) and continue to only
cite URLs present in the research above.

Critique of previous draft:
{feedback}
"""
        report = writer_chain.invoke({"topic": topic, "research": revision_prompt})

    return report


if __name__ == "__main__":
    topic = input("Enter a research topic: ")
    final_report = run_research(topic)
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(final_report)