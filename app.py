"""
Streamlit UI for the Multi-Agent Research System.

Run:
    streamlit run app.py
"""

import sys
import io

# Windows UTF-8 fix
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import streamlit as st
from main import gather_research, extract_score, MAX_REVISIONS, SCORE_THRESHOLD
from agents import writer_chain, critic_chain

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Multi-Agent Research System")
st.caption("Powered by **Groq (llama-3.3-70b-versatile)** + **Tavily Search**")

st.markdown(
    """
    Enter any research topic below. The system will:
    1. 🔍 **Search** the web for relevant sources
    2. 📄 **Scrape** and read each source
    3. ✍️ **Write** a structured research report
    4. 🎯 **Critique** and revise until quality passes
    """
)

st.divider()

# ---------------------------------------------------------------------------
# Sidebar config
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")
    max_revisions = st.slider("Max Revisions", 1, 5, MAX_REVISIONS)
    score_threshold = st.slider("Quality Score Threshold", 1, 10, SCORE_THRESHOLD)
    sources = st.slider("Sources to Gather", 1, 10, 5)
    st.info("Higher threshold = stricter quality, more revisions.")

# ---------------------------------------------------------------------------
# Main input
# ---------------------------------------------------------------------------

topic = st.text_input(
    "Research Topic",
    placeholder="e.g. The impact of AI on software engineering jobs",
    help="Enter any topic you want a detailed research report on.",
)

run_btn = st.button("🚀 Run Research", type="primary", disabled=not topic.strip())

# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

if run_btn and topic.strip():
    log_container = st.empty()
    logs = []

    def log(msg: str):
        logs.append(msg)
        log_container.markdown(
            "\n".join(f"- {l}" for l in logs),
            unsafe_allow_html=False,
        )

    with st.spinner("Running research pipeline..."):

        # Step 1 & 2: Search + Scrape
        log(f"🔍 **[1/4]** Searching the web for: `{topic}`")
        research_notes = gather_research(topic)

        if not research_notes:
            st.error(
                "Could not gather research. Check your **TAVILY_API_KEY** and internet connection."
            )
            st.stop()

        log("📄 **[2/4]** Sources scraped and extracted")

        # Step 3: Write
        log("✍️ **[3/4]** Writing the research report...")
        report = writer_chain.invoke({"topic": topic, "research": research_notes})

        # Step 4: Critique + revise loop
        log("🎯 **[4/4]** Starting critic review loop...")
        final_score = None

        for attempt in range(1, max_revisions + 1):
            feedback = critic_chain.invoke({"report": report})
            score = extract_score(feedback)
            final_score = score
            log(f"   📊 Revision {attempt} — Critic score: **{score}/10**")

            if score >= score_threshold:
                log("   ✅ Score meets threshold — report accepted!")
                break

            if attempt == max_revisions:
                log(f"   ⚠️ Max revisions ({max_revisions}) reached — using latest draft.")
                break

            log(f"   🔄 Score below threshold — revising...")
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

    st.success(f"✅ Report complete! Final quality score: **{final_score}/10**")
    st.divider()

    # ---------------------------------------------------------------------------
    # Display report
    # ---------------------------------------------------------------------------

    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("📋 Final Research Report")
    with col2:
        st.download_button(
            label="⬇️ Download Report",
            data=report,
            file_name=f"report_{topic[:40].replace(' ', '_')}.md",
            mime="text/markdown",
        )

    st.markdown(report)
