![Multimodal RAG](https://img.shields.io/badge/Multimodal-RAG-blue)
![Gemini](https://img.shields.io/badge/Gemini-3.5%20Flash--Lite-orange)
![Google ADK](https://img.shields.io/badge/Google%20ADK-MoE%20Agents-purple)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20DB-green)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![Python](https://img.shields.io/badge/Python-3.12-yellow)

# DocuSteel AI — Multimodal Agentic RAG
### Multimodal Document Assistant | Built at Tata Steel SNTI Internship

## 🔗 Live Demo
[https://multimodal-agentic-rag.streamlit.app/](https://multimodal-agentic-rag.streamlit.app/)

---

## 📌 Overview

**DocuSteel AI** is a **Multimodal Agentic RAG assistant** built with a **Mixture of Experts (MoE)** architecture for anyone working with documents — from students and researchers reading lecture notes and papers to teams managing reports, manuals, and presentations (`PDF`, `PPTX`, and `DOCX`).

Originated during my AI Internship at **Tata Steel SNTI, Jamshedpur**, it extracts written prose, tables, embedded visuals, and drawn vector diagrams. A **Google ADK Router Agent** classifies each query (with multi-turn follow-up context), Python executes metadata- and namespace-filtered retrieval from **Pinecone**, and the chosen **Google ADK Specialist Expert** (`text_expert`, `visual_expert`, or `synthesis_expert`) answers directly — using **2 generation calls per question**.

---

## 🏗️ System Architecture

### End-to-End Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend Layer (app.py · Streamlit)"]
        UI["Login / Register · File Upload · Chat UI"]
        SafeRender["HTML Escaping + Badge Extractor + Word Streaming"]
    end

    subgraph API["API & Auth Layer (api.py · FastAPI)"]
        Auth["PBKDF2 + HMAC-SHA256 Bearer Auth (/auth/login, /auth/register)"]
        Guard["User Namespace Guard + Upload Size Limit (25 MB)"]
        Worker["Non-Blocking Worker Pool (asyncio.to_thread)"]
    end

    subgraph Ingestion["Multimodal Ingestion Pipeline (agent.py)"]
        Parse["Extract Text, Markdown Tables, Grouped Shapes & Images"]
        Filter["Icon Filter (>=80x80px, >=5KB) + SHA-256 Deduplication"]
        Cache["Disk Image Cache (rag_cache/)"]
        Vision["Gemini Vision (gemini-3.5-flash-lite)"]
        Embed["Embeddings (gemini-embedding-001 · 768-dim)"]
    end

    subgraph VectorDB["Pinecone Cloud Vector Store"]
        NS["Per-User Namespace (namespace = authenticated user)"]
    end

    subgraph MoE["2-Call ADK Mixture-of-Experts Query Pipeline (agent.py)"]
        Router["Call 1: ADK Router Agent\n(Classifies intent + resolves follow-up context)"]
        Search["Code Retrieval (0 LLM calls)\nMetadata Filter: text | image | all"]
        Experts["Call 2: Chosen ADK Expert\n(Text | Visual | Synthesis)"]
        Session["ADK InMemorySessionService\n(Auto-recovers missing sessions)"]
    end

    UI -->|HTTPS + Bearer Token| Auth
    Auth --> Guard --> Worker
    Worker -->|POST /upload| Parse
    Parse --> Filter
    Filter -->|Cache Hit| Embed
    Filter -->|Cache Miss| Vision --> Cache --> Embed
    Embed -->|Deterministic ASCII IDs| NS

    Worker -->|POST /chat| Router
    Session <-->|Turn History| Router
    Router -->|RouteDecision JSON| Search
    Search <-->|Top-K Cosine Search| NS
    Search --> Experts
    Experts -->|Append Answer to History| Session
    Experts --> SafeRender
```

### Query & Follow-Up Flow (2 Generation Calls)

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit (app.py)
    participant API as FastAPI (api.py)
    participant Router as ADK Router (Call 1)
    participant DB as Pinecone (User Namespace)
    participant Expert as ADK Expert (Call 2)

    User->>UI: Ask question or follow-up
    UI->>API: POST /chat (Bearer token + session_id)
    API->>API: Verify token & ensure_session()
    API->>Router: Run with user session history
    Router-->>API: RouteDecision { expert, search_query, context_summary }
    API->>DB: Embed search_query (768-dim) & query with metadata filter
    DB-->>API: Top-K matching chunks (text, image, or both)
    API->>Expert: Prompt with retrieved chunks + context_summary + question
    Expert-->>API: Cited answer (or natural not-found response)
    API->>Router: Append answer to session history for next turn
    API-->>UI: { answer, session_id }
    UI-->>User: Escaped text + Expert badge + Streamed reply
```

---

## ⚙️ How Each Stage Works

1. **Authentication & Multi-User Isolation (`api.py`, `app.py`)**
   - Users register or sign in via `/auth/register` or `/auth/login`. Passwords are salted and hashed with `PBKDF2-HMAC-SHA256`, and sessions use `HMAC-SHA256` signed Bearer tokens.
   - Every upload, list, delete, and chat request derives the user identity exclusively from the verified token and isolates all vectors inside `namespace = user_id` in Pinecone.

2. **Non-Blocking Multimodal Ingestion (`api.py`, `agent.py`)**
   - `POST /upload` enforces `MAX_UPLOAD_MB` (default `25 MB`) and runs ingestion in `asyncio.to_thread(...)` so the FastAPI event loop remains responsive for `/health` and `/chat`.
   - **Text & Structure:** Extracts prose, Markdown-formatted tables (`PyMuPDF` `find_tables()`, `python-docx` tables, `python-pptx` tables), and grouped PowerPoint diagram shapes (`[Diagram Group]`), chunked into **500-word** segments with **50-word** overlap.
   - **Visuals & Caching:** Filters out small icons (`< 80x80 px`, `< 10,000 px²`, `< 5 KB`, or thin divider lines), deduplicates identical images via SHA-256, renders vector-heavy PDF pages (`>= 10` drawings) when needed, and caches Gemini Vision descriptions in `rag_cache/`.
   - **Stable Storage & Honest Reporting:** Stores full chunk text with deterministic ASCII vector IDs (`make_vector_id`), removes stale vectors for the same filename on re-upload, and returns a structured status (`success`, `partial`, or `failed`).

3. **2-Call ADK Mixture-of-Experts Retrieval (`agent.py`)**
   - **Call 1 — ADK Router:** Outputs a structured `RouteDecision` (`text_expert`, `visual_expert`, `synthesis_expert`, or `list_documents`) plus a self-contained `search_query` and `context_summary` for follow-up questions.
   - **Code Search (0 LLM calls):** Python embeds `search_query` with `gemini-embedding-001` (768 dimensions) and queries Pinecone with metadata filtering (`type == "text"` top-5, `type == "image"` top-5, or all chunks top-10).
   - **Call 2 — ADK Specialist Expert:** Generates the final answer strictly from the retrieved chunks with `[Source: <filename>, Page: <page>]` citations (or a natural "not mentioned" reply without false citations).
   - **Reliability & Safety:** Retries only the individual failed call on transient `503`/per-minute `429` errors, stops immediately (`QuotaExhaustedError`, 0 retries) on daily quota exhaustion, auto-creates missing chat sessions, and escapes HTML before rendering.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|------|------------|---------|
| **LLM & Vision** | Google Gemini (`gemini-3.5-flash-lite`, configurable in `.env`) | ADK router, specialist experts, and diagram/image descriptions |
| **Embeddings** | `gemini-embedding-001` | 768-dimensional semantic vectors |
| **Agent Framework** | Google ADK (`Agent`, `Runner`, `InMemorySessionService`) | Router + 3 specialist experts + multi-turn session memory |
| **Vector Store** | Pinecone | Cloud cosine similarity search with metadata filters & user namespaces |
| **Document Parsing** | `PyMuPDF`, `python-pptx`, `python-docx`, `Pillow` | Text, tables, grouped shapes, vector-page rendering, and image extraction |
| **Backend API** | FastAPI + Uvicorn | Non-blocking REST API + PBKDF2/HMAC Bearer authentication |
| **Frontend UI** | Streamlit + `httpx` | Decoupled chat interface with expert badges, upload, and delete |
| **Containers** | Docker & Docker Compose | Multi-service deployment (`Dockerfile.backend`, `Dockerfile.frontend`) |

---

## 🔧 Setup & Running Locally

### 1. Clone and install dependencies
```bash
git clone https://github.com/prajakta-k19/multimodal-agentic-rag.git
cd multimodal-agentic-rag
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your keys:
```bash
cp .env.example .env
# Windows PowerShell: Copy-Item .env.example .env
```

> Create a Pinecone index named `multimodal-rag` with **768 dimensions** and **cosine** metric.

### 3. Run the FastAPI backend & Streamlit frontend
Terminal 1 (backend):
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

Terminal 2 (frontend):
```bash
python -m streamlit run app.py
```

### 4. Run with Docker Compose
```bash
cp .env.example .env
# Add your GOOGLE_API_KEY, PINECONE_API_KEY, and AUTH_SECRET to .env
docker compose up --build
```
- Backend API: `http://localhost:8000/health`
- Frontend UI: `http://localhost:8501`

---

## 🔌 API Endpoints (`api.py`)

All document, session, and chat routes require `Authorization: Bearer <token>`.

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `GET` | `/health` | Public | Health check, active model, and upload size limit |
| `POST` | `/auth/register` | Public | Register a new user and return a Bearer token |
| `POST` | `/auth/login` | Public | Authenticate user and return a Bearer token |
| `GET` | `/auth/me` | Bearer | Return the currently authenticated username |
| `POST` | `/upload` | Bearer | Non-blocking upload & ingestion (`pdf`, `pptx`, `docx`) |
| `GET` | `/list` or `/documents` | Bearer | List ingested documents in the user's namespace |
| `DELETE` | `/delete` or `/documents/{doc_id}` | Bearer | Delete a document's vectors from the user's namespace |
| `POST` | `/sessions` | Bearer | Create a new ADK conversation session |
| `POST` | `/chat` | Bearer | Query the 2-call MoE pipeline (auto-creates missing sessions) |

---

## 🧪 Running Tests

All tests use mocked Gemini and Pinecone clients (zero API quota required):
```bash
python -m pytest -v
```

---

## 📁 Project Structure

```
multimodal-agentic-rag/
├── agent.py              # Ingestion pipeline + 2-call ADK MoE router & experts
├── api.py                # FastAPI backend (auth, non-blocking upload, chat, CRUD)
├── app.py                # Decoupled Streamlit UI (calls only FastAPI)
├── tests/
│   └── test_app_and_agent.py
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── .gitignore
├── requirements.txt
├── sample.pdf
├── sample.pptx
└── README.md
```

---

## 👩‍💻 Author

**Prajakta Kuila**  
AI Intern — Tata Steel SNTI  
[github.com/prajakta-k19](https://github.com/prajakta-k19)
