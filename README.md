# DataMind AI

A local AI data analyst. Upload a CSV or Excel file, ask questions in plain English, and get answers calculated from your own data, with tables and charts.

It runs on a CPU-only laptop with 8 GB RAM, using Ollama with Llama 3.2 1B. No paid API is needed.

## Problem

Language models can invent numbers. DataMind AI lets the model only **choose** a tool. Python and DuckDB do every calculation, and answers are built from their output.

## Features

- CSV and Excel upload with worksheet, encoding and delimiter handling
- Data profile: statistics, missing values, duplicates, outliers, correlations and quality warnings
- LangGraph agent with 12 validated tools and a tool-call limit
- Keyword fallback when the model is unavailable or returns invalid output
- Read-only, single-table SQL on DuckDB with a timeout and row cap
- Bar, line, pie, histogram, scatter and box charts (Plotly)
- Chat charts and rule-based follow-ups, such as "show its monthly performance"
- Web interface, plus an alternative Streamlit interface

## Architecture

```mermaid
flowchart LR
    UI[Web UI] --> API[FastAPI]
    API --> RULES[Chart and follow-up rules]
    API --> AGENT[LangGraph agent]
    AGENT <--> LLM[Ollama: Llama 3.2 1B]
    AGENT --> TOOLS[Validated tools]
    TOOLS --> DATA[Pandas and DuckDB]
    RULES --> DATA
```

## Agent workflow

```mermaid
flowchart TD
    Q[Question] --> S{Simple keyword match?}
    S -- Yes --> A[Run tool]
    S -- No --> P[Model picks a tool]
    P -- Invalid or unavailable --> F[Fallback router]
    P -- Tool call --> A
    F --> A
    A -- Tool error and limit not reached --> P
    A -- Success or limit reached --> R[Build answer from results]
    P -- No tool --> R
```

## Technology

Python 3.11, FastAPI, Pydantic, LangGraph, Ollama, Pandas, NumPy, SciPy, DuckDB, Plotly, Streamlit, Pytest, Ruff.

## Setup (Windows PowerShell)

Install Python 3.11, Git and [Ollama](https://ollama.com), then run:

```powershell
git clone https://github.com/Tholkappiyan67/DATAMIND-AI.git
cd DATAMIND-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull llama3.2:1b
uvicorn web:app
```

Open <http://127.0.0.1:8000>. API documentation is at <http://127.0.0.1:8000/docs>.

For the Streamlit interface, keep the server running and start this in a second window:

```powershell
streamlit run frontend\app.py --server.maxUploadSize 20
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MAX_UPLOAD_MB` | 20 | Upload size limit |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `llama3.2:1b` | Model name |
| `MAX_TOOL_CALLS` | 5 | Agent step limit |
| `QUERY_TIMEOUT_SECONDS` | 10 | SQL time limit |

## Example questions

- How many records are there?
- Are there any missing values?
- Which region has the highest revenue?
- Show its monthly performance
- Show revenue share by product as a pie chart

The region, product and revenue examples need a dataset with those columns.

## API

Dataset, chat and chart requests need an `X-Session-ID` header of 32 lowercase hex characters.

| Method and path | Purpose |
|---|---|
| `GET /health` | Server and model status |
| `POST /datasets` | Upload |
| `GET /datasets` | List |
| `GET /datasets/{id}` | Metadata |
| `GET /datasets/{id}/preview` | First rows |
| `GET /datasets/{id}/profile` | Data profile |
| `DELETE /datasets/{id}` | Delete |
| `POST /chat` | Ask the agent |
| `POST /assistant` | Chat charts and follow-ups |
| `POST /analysis/chart` | Chart data |

## Tests

```powershell
pytest -q
ruff check .
```

## Security

- No model-generated Python is executed
- Tool arguments are validated, and unknown fields are rejected
- SQL is restricted to `SELECT` on one table, with external access disabled
- Datasets are separated by session ID

## Known limitations

- Session IDs are not user authentication. Do not expose this app publicly.
- Datasets are held in memory and are lost when the server restarts. Chat history is lost on page refresh.
- The 1B model often struggles to pick the right tool. Keyword rules can misread unusual wording.
- Follow-up memory is rule-based, not full conversation memory.
- The SQL validator rejects subqueries, joins and `WITH`.
- The web interface loads styling, fonts and Plotly from the internet.
- Agent accuracy has not been benchmarked yet.

## Planned

Data cleaning with preview, report export, an agent evaluation benchmark, persistent history and Docker.
