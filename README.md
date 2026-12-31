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

**DocuSteel AI** is a **Multimodal Agentic RAG assistant** built with a **Mixture of Experts (MoE)** architecture for anyone working with documents — from students and researchers reading lecture notes and papers to teams managing reports, manuals, and presentations (PDF, PPTX, and DOCX).

Originated during my AI Internship at **Tata Steel SNTI, Jamshedpur**, it extracts text, tables, embedded images, and drawn diagrams. A **Google ADK Router Agent** classifies each incoming query (with multi-turn follow-up context), Python executes metadata- and namespace-filtered retrieval from **Pinecone**, and the chosen **Google ADK Specialist Expert** (`text_expert`, `visual_expert`, or `synthesis_expert`) answers directly — using **2 generation calls per question**.

---

## 🚀 Features

- **2-call ADK Mixture of Experts** — ADK Router picks the expert and search query, code runs Pinecone retrieval, and the chosen ADK Expert answers directly
- **Multimodal ingestion** — PDF, PPTX, and DOCX with text, table, grouped/drawn diagram, and image extraction
- **Smart image filtering & caching** — skips icons/tiny images and duplicate hashes, and caches Gemini Vision descriptions in `rag_cache/`
- **Reliable ingestion & retries** — full chunk storage, deterministic ASCII vector IDs, re-upload deduplication, honest `success`/`partial`/`failed` reporting, per-call retries, and immediate stop on daily quota exhaustion
- **Multi-user isolation & safety** — per-user Pinecone namespaces, document deletion, configurable upload size limits, empty-reply fallbacks, and HTML escaping
- **Decoupled architecture** — FastAPI backend (`api.py`) + Streamlit frontend (`app.py`) + Docker Compose support

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Google Gemini (`gemini-3.5-flash-lite`, configurable in `.env`) | Generation model for ADK router, experts, and vision |
| `gemini-embedding-001` | Text embeddings — 768 dimensions |
| Google ADK | Agent framework — Router + 3 expert sub-agents + sessions |
| Pinecone | Cloud vector database with metadata filtering & user namespaces |
| PyMuPDF / python-pptx / python-docx | PDF, PowerPoint, and Word text, table, diagram, and image extraction |
| FastAPI & Uvicorn | REST API backend (`api.py`) |
| Streamlit | Chat UI frontend (`app.py`) |
| Docker & Docker Compose | Containerized backend + frontend deployment |

---

## 🏗️ Architecture

```
          User Query (Streamlit UI -> POST /chat)
                         │
                         ▼
          ┌─────────────────────────────┐
          │   ADK Router Agent (Call 1) │  ← Classifies query & resolves follow-ups
          └──────────────┬──────────────┘
                         │
                         ▼
          ┌─────────────────────────────┐
          │  Code Search (Pinecone NS)  │  ← 0 LLM calls (text / image / all)
          └──────────────┬──────────────┘
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
          ┌───────┐  ┌──────┐  ┌──────────┐
          │ Text  │  │Visual│  │Synthesis │  ← ADK Expert (Call 2)
          │Expert │  │Expert│  │ Expert   │
          └───────┘  └──────┘  └──────────┘
                         │
                         ▼
            Escaped & Streamed Answer + Citations
```

---

## 🔧 Setup & Running Locally

### 1. Clone and install dependencies
```bash
git clone https://github.com/prajakta-k19/multimodal-agentic-rag.git
cd multimodal-agentic-rag
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and fill in your API keys:
```bash
cp .env.example .env
```

> Create a Pinecone index named `multimodal-rag` with **768 dimensions** and **cosine** metric.

### 3. Run the FastAPI backend & Streamlit frontend
Terminal 1 (backend):
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Terminal 2 (frontend):
```bash
python -m streamlit run app.py
```

### 4. Run with Docker Compose
```bash
cp .env.example .env
# Add your GOOGLE_API_KEY and PINECONE_API_KEY to .env
docker compose up --build
```
- Backend API: `http://localhost:8000/health`
- Frontend UI: `http://localhost:8501`

---

## 🔌 API Endpoints (`api.py`)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check, active model, and upload limit |
| `POST` | `/upload` | Upload & ingest PDF/PPTX/DOCX for a `user_id` |
| `GET` | `/list` or `/documents` | List ingested documents for a `user_id` |
| `DELETE` | `/delete` or `/documents/{doc_id}` | Delete a document's vectors for a `user_id` |
| `POST` | `/sessions` | Create a new ADK conversation session |
| `POST` | `/chat` | Ask a question (with follow-up session support) |

---

## 🧪 Running Tests

All tests use mocked Gemini and Pinecone clients (no API quota required):
```bash
python -m pytest -v
```

---

## 📁 Project Structure

```
multimodal-agentic-rag/
├── agent.py              # Ingestion pipeline + ADK MoE router & experts
├── api.py                # FastAPI backend
├── app.py                # Streamlit UI (calls only FastAPI)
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
