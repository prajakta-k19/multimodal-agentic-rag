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

## 🏗️ How It Works (Architecture)

### 1. Document Upload Flow
```mermaid
flowchart LR
    A["User Logs In\n(Streamlit UI)"] --> B["Upload File\n(FastAPI Backend)"]
    B --> C["Extract Content\nText, Tables & Diagrams"]
    C --> D["Describe Images\nGemini Vision + Cache"]
    D --> E[("Save in Pinecone\nUser's Private Space")]
```

### 2. Question & Answer Flow (2 AI Calls per Question)
```mermaid
flowchart LR
    Q["User Question"] --> R["Call 1: ADK Router\nPicks Expert & Search Query"]
    R --> S["Code Searches Pinecone\n(0 AI Calls)"]
    S --> E1["🔵 Text Expert"]
    S --> E2["🟢 Visual Expert"]
    S --> E3["🟡 Synthesis Expert"]
    E1 & E2 & E3 --> Ans["Call 2: Cited Answer\n+ Saved for Follow-ups"]
```

---

## ✨ Key Highlights

- **Per-User Privacy:** Accounts use hashed passwords and signed Bearer tokens; every user's documents live in an isolated Pinecone namespace.
- **Smart Multimodal Ingestion:** Extracts full text chunks, Markdown tables, grouped PowerPoint diagrams, and vector-heavy PDF pages. Skips small icons and duplicate images, caches Gemini Vision descriptions locally, and deduplicates re-uploads using deterministic vector IDs.
- **Fast, Cost-Efficient 2-Call Routing:** Only 2 AI generation calls per question (Router → Code Search → Expert), with per-call retries and automatic stop on daily quota limits.
- **Multi-Turn Memory & Citations:** Remembers follow-up context across turns, recovers expired sessions automatically, and cites exact source files and page numbers without fabricating on missing info.
- **Non-Blocking Uploads & Document Control:** Runs file processing in background worker threads so the API stays responsive, reports honest `success` / `partial` / `failed` status, and supports one-click document deletion.
- **Safe & Resilient UI:** Enforces upload size limits (25 MB default), escapes raw HTML in responses, handles empty replies gracefully, and streams answers with color-coded expert badges.
- **Decoupled & Container-Ready:** Clean separation between the FastAPI backend and Streamlit frontend, with Dockerfiles and `docker-compose.yml` for one-command deployment.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|------|------------|---------|
| **LLM & Vision** | Google Gemini (`gemini-3.5-flash-lite`) | ADK router, specialist experts, and diagram/image descriptions |
| **Embeddings** | `gemini-embedding-001` | 768-dimensional semantic vectors |
| **Agent Framework** | Google ADK | Router + 3 specialist experts + session memory |
| **Vector Store** | Pinecone | Cloud cosine similarity search with metadata filters & user namespaces |
| **Document Parsing** | `PyMuPDF`, `python-pptx`, `python-docx`, `Pillow` | Text, tables, grouped shapes, vector-page rendering, and image extraction |
| **Backend API** | FastAPI + Uvicorn | Non-blocking REST API + Bearer authentication |
| **Frontend UI** | Streamlit + `httpx` | Decoupled chat interface with expert badges, upload, and delete |
| **Containers** | Docker & Docker Compose | Multi-service deployment |

---

## 🔧 Setup & Running Locally

### 1. Clone and install dependencies
```bash
git clone https://github.com/prajakta-k19/multimodal-agentic-rag.git
cd multimodal-agentic-rag
pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
# Windows PowerShell: Copy-Item .env.example .env
```

> Create a Pinecone index named `multimodal-rag` with **768 dimensions** and **cosine** metric.

### 3. Start the Backend & Frontend
Terminal 1 (backend):
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

Terminal 2 (frontend):
```bash
python -m streamlit run app.py
```

### 4. Or run with Docker Compose
```bash
docker compose up --build
```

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
| `POST` | `/chat` | Bearer | Query the 2-call MoE pipeline |

---

## 📁 Project Structure

```
multimodal-agentic-rag/
├── agent.py              # Ingestion pipeline + 2-call ADK MoE router & experts
├── api.py                # FastAPI backend (auth, non-blocking upload, chat, CRUD)
├── app.py                # Decoupled Streamlit UI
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
