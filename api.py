"""
FastAPI backend for the Multi-Agent Research System.

Endpoints:
    GET  /health          -- liveness check
    POST /research        -- run the full research pipeline
    POST /research/stream -- same but streams progress as Server-Sent Events
"""

import asyncio
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from main import gather_research, extract_score, MAX_REVISIONS, SCORE_THRESHOLD
from agents import writer_chain, critic_chain

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Agent Research API",
    description="Search -> Scrape -> Write -> Critique -> Revise pipeline powered by Groq + Tavily",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ResearchRequest(BaseModel):
    topic: str


class ResearchResponse(BaseModel):
    topic: str
    report: str
    final_score: int | None = None


class HealthResponse(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Utility"])
def health():
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse, tags=["Research"])
def research(req: ResearchRequest):
    """
    Run the full research pipeline synchronously and return the finished report.
    """
    research_notes = gather_research(req.topic)
    if not research_notes:
        return ResearchResponse(
            topic=req.topic,
            report="Could not gather any research. Check your TAVILY_API_KEY and internet connection.",
        )

    report = writer_chain.invoke({"topic": req.topic, "research": research_notes})
    final_score = None

    for attempt in range(1, MAX_REVISIONS + 1):
        feedback = critic_chain.invoke({"report": report})
        score = extract_score(feedback)
        final_score = score

        if score >= SCORE_THRESHOLD or attempt == MAX_REVISIONS:
            break

        revision_prompt = f"""
{research_notes}

---
Revise the report to address this critique. Keep the same structure
(Introduction, Key Findings, Conclusion, Sources) and continue to only
cite URLs present in the research above.

Critique of previous draft:
{feedback}
"""
        report = writer_chain.invoke({"topic": req.topic, "research": revision_prompt})

    return ResearchResponse(topic=req.topic, report=report, final_score=final_score)


@app.post("/research/stream", tags=["Research"])
async def research_stream(req: ResearchRequest):
    """
    Same pipeline but streams progress messages as Server-Sent Events.
    Each event is prefixed with 'data: '.
    The final event is prefixed with 'data: [REPORT]'.
    """

    async def event_gen() -> AsyncGenerator[str, None]:
        loop = asyncio.get_event_loop()

        yield f"data: Searching the web for: {req.topic}\n\n"
        research_notes = await loop.run_in_executor(None, gather_research, req.topic)

        if not research_notes:
            yield "data: [ERROR] No research gathered. Check TAVILY_API_KEY.\n\n"
            return

        yield "data: Writing the report...\n\n"
        report = await loop.run_in_executor(
            None, writer_chain.invoke, {"topic": req.topic, "research": research_notes}
        )

        for attempt in range(1, MAX_REVISIONS + 1):
            feedback = await loop.run_in_executor(
                None, critic_chain.invoke, {"report": report}
            )
            score = extract_score(feedback)
            yield f"data: Critic score (revision {attempt}): {score}/10\n\n"

            if score >= SCORE_THRESHOLD or attempt == MAX_REVISIONS:
                break

            yield f"data: Revising report (attempt {attempt})...\n\n"
            revision_prompt = f"""
{research_notes}

---
Revise the report to address this critique. Keep the same structure
(Introduction, Key Findings, Conclusion, Sources) and continue to only
cite URLs present in the research above.

Critique of previous draft:
{feedback}
"""
            report = await loop.run_in_executor(
                None, writer_chain.invoke, {"topic": req.topic, "research": revision_prompt}
            )

        yield "data: [REPORT]\n\n"
        yield f"data: {report}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
