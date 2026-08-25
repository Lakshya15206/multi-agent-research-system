# Multi-Agent Research System

A production-ready AI research assistant that autonomously searches the web, reads sources, writes a structured report, and self-critiques to improve quality — all powered by **Groq (llama-3.3-70b-versatile)** and **Tavily Search**.

---

## Architecture

```
User Input (topic)
       |
       v
 [1] search_web()        <- Tavily API: finds top N sources
       |
       v
 [2] scrape()            <- requests + BeautifulSoup: reads each URL
       |
       v
 [3] writer_chain        <- Groq LLM: writes structured report
       |
       v
 [4] critic_chain        <- Groq LLM: scores and critiques
       |
   score >= 7?
   /         \
 Yes          No (up to 2 revisions)
  |            |
  v            v
Final       writer_chain (revise)
Report
```

---

## Features

- **Deterministic pipeline** — search and scrape always run (no LLM decides whether to call tools)
- **Critic-revision loop** — report is scored and revised up to `MAX_REVISIONS` times
- **Three interfaces** — CLI, Streamlit UI, FastAPI REST API
- **Grounded citations** — writer is instructed to only cite URLs present in the scraped research
- **Windows-safe** — UTF-8 output encoding handled automatically

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/multi-agent-research-system.git
cd multi-agent-research-system
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and fill in:

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

- Get a **Groq** key at [console.groq.com](https://console.groq.com) (free tier available)
- Get a **Tavily** key at [app.tavily.com](https://app.tavily.com) (free tier available)

---

## Usage

### CLI

```bash
python main.py
```

### Streamlit UI (recommended)

```bash
streamlit run app.py
```

Opens a browser UI at `http://localhost:8501` with:
- Topic input
- Live progress log
- Formatted final report
- Download button (`.md` file)
- Sidebar controls for revisions, quality threshold, and number of sources

### FastAPI Backend

```bash
uvicorn api:app --reload
```

Interactive API docs at `http://localhost:8000/docs`

#### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/research` | Run full pipeline, return JSON |
| `POST` | `/research/stream` | Same, streamed as Server-Sent Events |

**Example request:**

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "The future of quantum computing"}'
```

---

## Configuration

Edit these constants in `main.py`:

| Constant | Default | Description |
|----------|---------|-------------|
| `MAX_REVISIONS` | `2` | Max critic-revision cycles |
| `SCORE_THRESHOLD` | `7` | Minimum score (out of 10) to accept report |
| `SOURCES_PER_TOPIC` | `5` | Number of web sources to gather |

---

## Project Structure

```
.
├── main.py           # Core pipeline logic + CLI entry point
├── agents.py         # LLM chains (writer + critic)
├── tools.py          # Search (Tavily) + scrape (requests/BS4) tools
├── app.py            # Streamlit UI
├── api.py            # FastAPI REST backend
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variable template
└── README.md
```

---

## License

MIT
