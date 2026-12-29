# ────────────────────────────────────────────────────────────────
#  agent.py  –  Multimodal Agentic RAG · Mixture of Experts
# ────────────────────────────────────────────────────────────────

import asyncio
import concurrent.futures
import hashlib
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Literal

import fitz
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.adk.agents import Agent
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from PIL import Image
from pinecone import Pinecone
from pptx import Presentation
from pydantic import BaseModel, Field

load_dotenv()

# ── Configuration ────────────────────────────────────────────────
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "multimodal-rag")
CACHE_DIR = Path(os.getenv("RAG_CACHE_DIR", "rag_cache"))

# Lazily initialized clients (also patchable in tests)
client = None
pc = None
index = None


def _get_client():
    global client
    if client is None:
        client = genai.Client(
            api_key=os.getenv("GOOGLE_API_KEY"),
            http_options=types.HttpOptions(api_version="v1beta"),
        )
    return client


def _get_index():
    global pc, index
    if index is None:
        if pc is None:
            pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        index = pc.Index(PINECONE_INDEX)
    return index


# ════════════════════════════════════════════════════════════════
#  QUOTA & RETRY HELPERS
# ════════════════════════════════════════════════════════════════

class QuotaExhaustedError(RuntimeError):
    """Raised when the daily Gemini API quota is exhausted (do not retry)."""


def is_daily_quota_exhausted(exc: Exception) -> bool:
    """Return True if the exception indicates daily quota exhaustion."""
    msg = str(exc).lower()
    if any(tok in msg for tok in ("per_minute", "perminute", "per minute", "rpm", "tpm")):
        return False
    return any(
        tok in msg
        for tok in (
            "perday",
            "per_day",
            "per day",
            "daily",
            "requestsperday",
            "generaterequestsperday",
        )
    )


def is_transient_error(exc: Exception) -> bool:
    """Return True for retryable transient errors (503, per-minute 429, etc.)."""
    if is_daily_quota_exhausted(exc):
        return False
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("503", "unavailable", "high demand", "429", "resource_exhausted", "rate limit")
    )


def _call_with_retry(fn, max_attempts: int = 3, base_delay: float = 5.0):
    """Retry only the given callable on transient errors; stop on daily quota."""
    last_error = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except QuotaExhaustedError:
            raise
        except Exception as e:
            if is_daily_quota_exhausted(e):
                raise QuotaExhaustedError(
                    "Daily Gemini API quota is exhausted. Stopping without further retries."
                ) from e
            last_error = e
            if is_transient_error(e) and attempt < max_attempts - 1:
                wait = base_delay * (attempt + 1)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Call failed after retries.") from last_error


async def _run_async_with_retry(coro_factory, max_attempts: int = 3, base_delay: float = 8.0):
    """Retry an async operation factory on transient errors; stop on daily quota."""
    last_error = None
    for attempt in range(max_attempts):
        try:
            return await coro_factory()
        except QuotaExhaustedError:
            raise
        except Exception as e:
            if is_daily_quota_exhausted(e):
                raise QuotaExhaustedError(
                    "Daily Gemini API quota is exhausted. Stopping without further retries."
                ) from e
            last_error = e
            if is_transient_error(e) and attempt < max_attempts - 1:
                wait = base_delay * (attempt + 1)
                await asyncio.sleep(wait)
                continue
            raise
    raise RuntimeError(
        "The model is temporarily unavailable after 3 retries. Please try again shortly."
    ) from last_error


# ════════════════════════════════════════════════════════════════
#  IMAGE FILTERING & DESCRIPTION CACHE
# ════════════════════════════════════════════════════════════════

def _image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def is_valid_content_image(
    image_bytes: bytes,
    min_bytes: int = 5000,
    min_dim: int = 80,
    min_area: int = 10000,
) -> bool:
    """Filter out tiny icons, bullets, spacers, and unreadable images."""
    if not image_bytes or len(image_bytes) < min_bytes:
        return False
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
    except Exception:
        return False

    if w < min_dim or h < min_dim or (w * h) < min_area:
        return False
    if min(w, h) < 40 and max(w / h, h / w) > 12:
        return False
    return True


def _get_cached_image_description(img_hash: str) -> str | None:
    cache_file = CACHE_DIR / f"{img_hash}.json"
    if cache_file.exists():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            desc = data.get("description")
            if isinstance(desc, str) and desc.strip():
                return desc
        except Exception:
            return None
    return None


def _save_cached_image_description(img_hash: str, description: str) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE_DIR / f"{img_hash}.json"
        cache_file.write_text(
            json.dumps({"hash": img_hash, "description": description}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


# ════════════════════════════════════════════════════════════════
#  INGESTION HELPERS
# ════════════════════════════════════════════════════════════════

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def get_embedding(text):
    def _embed():
        result = _get_client().models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
        )
        return result.embeddings[0].values

    try:
        return _call_with_retry(_embed, max_attempts=3, base_delay=5.0)
    except QuotaExhaustedError:
        raise
    except Exception:
        return None


def describe_image(image_bytes, ext="png"):
    img_hash = _image_hash(image_bytes)
    cached = _get_cached_image_description(img_hash)
    if cached is not None:
        return cached

    mime = "image/jpeg" if ext.lower() in ["jpg", "jpeg"] else f"image/{ext.lower()}"

    def _describe():
        response = _get_client().models.generate_content(
            model=GENERATION_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime),
                types.Part.from_text(
                    text="Describe this image in detail. If it contains a diagram, "
                         "chart, or flowchart, explain each component and how they connect."
                ),
            ],
        )
        return response.text

    try:
        desc = _call_with_retry(_describe, max_attempts=3, base_delay=5.0)
        if desc and desc.strip():
            _save_cached_image_description(img_hash, desc)
        return desc
    except QuotaExhaustedError:
        raise
    except Exception:
        return None


def extract_text_from_pdf(pdf_path):
    doc, texts = fitz.open(pdf_path), []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            texts.append({"page": page_num + 1, "text": text.strip()})
    return texts


def extract_images_from_pdf(pdf_path):
    doc, images = fitz.open(pdf_path), []
    for page_num in range(len(doc)):
        for img in doc[page_num].get_images():
            base = doc.extract_image(img[0])
            if is_valid_content_image(base["image"]):
                images.append({"page": page_num + 1, "data": base["image"], "ext": base["ext"]})
    return images


def extract_from_docx(docx_path):
    doc = Document(docx_path)
    full_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
    texts = [{"page": 1, "text": full_text}] if full_text else []
    images = []
    with zipfile.ZipFile(docx_path) as z:
        for name in z.namelist():
            if name.startswith("word/media/"):
                ext = name.rsplit(".", 1)[-1].lower()
                data = z.read(name)
                if ext in ["png", "jpg", "jpeg"] and is_valid_content_image(data):
                    images.append({"page": 1, "data": data, "ext": ext})
    return texts, images


def extract_from_pptx(pptx_path):
    prs, texts, images = Presentation(pptx_path), [], []
    for slide_num, slide in enumerate(prs.slides):
        slide_text = ""
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text += shape.text + "\n"
            try:
                if hasattr(shape, "image"):
                    data = shape.image.blob
                    if is_valid_content_image(data):
                        images.append({"page": slide_num + 1, "data": data, "ext": "png"})
            except Exception:
                continue
        if slide_text.strip():
            texts.append({"page": slide_num + 1, "text": slide_text.strip()})
    return texts, images


def ingest_document(file_path, doc_name=None):
    ext = file_path.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        texts = extract_text_from_pdf(file_path)
        images = extract_images_from_pdf(file_path)
    elif ext == "pptx":
        texts, images = extract_from_pptx(file_path)
    elif ext == "docx":
        texts, images = extract_from_docx(file_path)
    else:
        print(f"Unsupported format: {ext}")
        return

    doc_id, batch = (doc_name or os.path.basename(file_path)), []

    for item in texts:
        for chunk in chunk_text(item["text"]):
            emb = get_embedding(chunk)
            if emb:
                batch.append({
                    "id": f"{doc_id}_text_p{item['page']}_{abs(hash(chunk)) % 100000}",
                    "values": emb,
                    "metadata": {
                        "source": doc_id,
                        "page": item["page"],
                        "type": "text",
                        "content": chunk[:1000],
                    },
                })

    seen_hashes: set[str] = set()
    for img in images:
        if not is_valid_content_image(img["data"]):
            continue
        img_hash = _image_hash(img["data"])
        if img_hash in seen_hashes:
            continue
        seen_hashes.add(img_hash)

        desc = describe_image(img["data"], img["ext"])
        if desc:
            emb = get_embedding(desc)
            if emb:
                batch.append({
                    "id": f"{doc_id}_img_p{img['page']}_{abs(hash(desc)) % 100000}",
                    "values": emb,
                    "metadata": {
                        "source": doc_id,
                        "page": img["page"],
                        "type": "image",
                        "content": desc[:1000],
                    },
                })

    if batch:
        idx = _get_index()
        for i in range(0, len(batch), 100):
            idx.upsert(vectors=batch[i : i + 100])
        print(f"✓ {len(batch)} vectors ingested from: {doc_id}")
    else:
        print(f"⚠ No vectors from: {doc_id}")


def batch_ingest(folder_path):
    files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.rsplit(".", 1)[-1].lower() in {"pdf", "pptx", "docx"}
    ]
    print(f"Found {len(files)} document(s)")
    for i, fp in enumerate(files):
        print(f"\n[{i+1}/{len(files)}] {fp}")
        try:
            ingest_document(fp)
        except QuotaExhaustedError as e:
            print(f"✗ Stopping batch ingestion — {e}")
            break
        except Exception as e:
            print(f"✗ Failed: {fp} — {e}")
    print("\nDone.")


# ════════════════════════════════════════════════════════════════
#  PINECONE RETRIEVAL FUNCTIONS (called directly by code)
# ════════════════════════════════════════════════════════════════

def _pinecone_search(query: str, type_filter: str | None, top_k: int) -> dict:
    """Shared helper — Pinecone query with optional metadata filter."""
    emb = get_embedding(query)
    if not emb:
        return {"error": "Embedding failed — try again shortly.", "results": []}

    kwargs: dict = dict(vector=emb, top_k=top_k, include_metadata=True)
    if type_filter:
        kwargs["filter"] = {"type": {"$eq": type_filter}}

    results = _get_index().query(**kwargs)
    if not results.matches:
        return {"results": [], "message": "No relevant content found."}

    return {
        "results": [
            {
                "source": m.metadata.get("source", "unknown"),
                "page": m.metadata.get("page", "?"),
                "type": m.metadata.get("type", ""),
                "content": m.metadata.get("content", ""),
                "score": round(m.score, 3),
            }
            for m in results.matches
        ]
    }


def search_text_chunks(query: str) -> dict:
    """Search only prose/text passages from uploaded documents."""
    return _pinecone_search(query, type_filter="text", top_k=5)


def search_image_chunks(query: str) -> dict:
    """Search only image/diagram descriptions from uploaded documents."""
    return _pinecone_search(query, type_filter="image", top_k=5)


def search_all_chunks(query: str) -> dict:
    """Search ALL content (text + images) with a wider net (top-10)."""
    return _pinecone_search(query, type_filter=None, top_k=10)


def list_ingested_documents() -> dict:
    """Return all documents currently in the knowledge base."""
    try:
        dummy_emb = get_embedding("list all documents")
        if not dummy_emb:
            return {"documents": [], "count": 0}
        results = _get_index().query(vector=dummy_emb, top_k=200, include_metadata=True)
        sources = sorted({
            m.metadata["source"]
            for m in results.matches
            if m.metadata.get("source")
        })
        return {"documents": sources, "count": len(sources)}
    except QuotaExhaustedError:
        raise
    except Exception as e:
        return {"error": str(e), "documents": [], "count": 0}


# ════════════════════════════════════════════════════════════════
#  MIXTURE OF EXPERTS — ADK ROUTER + THREE SPECIALIST EXPERTS
# ════════════════════════════════════════════════════════════════

class RouteDecision(BaseModel):
    expert: Literal["text_expert", "visual_expert", "synthesis_expert", "list_documents"] = Field(
        description="Which expert should handle this query."
    )
    search_query: str = Field(
        description="Short, self-contained search query for Pinecone retrieval."
    )
    context_summary: str = Field(
        default="",
        description="1-2 sentence summary of previous turn context if this is a follow-up question.",
    )


_EXPERT_BADGES = {
    "text_expert": "🔵 Text Expert",
    "visual_expert": "🟢 Visual Expert",
    "synthesis_expert": "🟡 Synthesis Expert",
}

_CONTEXT_RULE = """
HANDLING CONTEXT FROM PREVIOUS TURNS:
If the prompt includes "Context from previous answer:", read it carefully
to understand what entity or topic the follow-up refers to.
NEVER respond with "I am a language model" or ignore the provided retrieved chunks."""


text_expert = Agent(
    name="text_expert",
    model=GENERATION_MODEL,
    description=(
        "Answers questions about written content in uploaded documents — "
        "policies, procedures, project descriptions, specs, and any text-based info."
    ),
    instruction="""You are the Text Expert for Tata Steel SNTI's document knowledge base.

You specialise in text passages: paragraphs, policies, procedures, specifications,
project descriptions, and written explanations from uploaded documents.

RULES (follow strictly every turn):
1. Answer ONLY from the retrieved document chunks provided in the prompt.
2. Cite every factual claim: [Source: <filename>, Page: <page>]
3. If information is not found in the retrieved chunks, say so. Never fabricate.
4. Use bullet points for multi-item answers; keep prose concise.
5. Do NOT invent details not present in the retrieved chunks.
""" + _CONTEXT_RULE,
)

visual_expert = Agent(
    name="visual_expert",
    model=GENERATION_MODEL,
    description=(
        "Explains diagrams, flowcharts, charts, figures, schematics, and other "
        "visual elements found in uploaded documents."
    ),
    instruction="""You are the Visual Expert for Tata Steel SNTI's document knowledge base.

You specialise in visual content: diagrams, flowcharts, schematics, charts, figures,
and image-based tables. The retrieved chunks contain Gemini-generated text descriptions
of images extracted from PDFs, slides, and Word files.

RULES (follow strictly every turn):
1. Answer ONLY from the retrieved visual descriptions provided in the prompt.
2. Walk through each component of a diagram and how they interconnect.
3. Cite every reference: [Source: <filename>, Page/Slide: <page>]
4. If no relevant visual is found, say so. Never guess.
""" + _CONTEXT_RULE,
)

synthesis_expert = Agent(
    name="synthesis_expert",
    model=GENERATION_MODEL,
    description=(
        "Compares, summarises, or analyses topics spanning multiple documents "
        "or requiring both text and visual content."
    ),
    instruction="""You are the Synthesis Expert for Tata Steel SNTI's document knowledge base.

You specialise in cross-document analysis: comparisons across files, broad topic
summaries, trend identification, and questions needing both prose and visuals.

RULES (follow strictly every turn):
1. Answer ONLY from the retrieved text and visual chunks provided in the prompt.
2. Explicitly name the documents and pages your answer draws from.
3. Cite every source: [Source: <filename>, Page: <page>]
4. Use headers to structure multi-part comparisons or analyses.
5. If evidence is insufficient, say what was and wasn't found.
""" + _CONTEXT_RULE,
)

router_agent = Agent(
    name="router",
    model=GENERATION_MODEL,
    description="Mixture-of-Experts orchestrator for Tata Steel SNTI document Q&A.",
    output_schema=RouteDecision,
    instruction="""You are the Router for an enterprise document Q&A system at Tata Steel SNTI.

Your ONLY job is to classify each query and produce a JSON routing decision.
NEVER answer domain questions yourself.

ROUTING TABLE:
- text_expert      → written content, policies, procedures, project info, specs
- visual_expert    → diagrams, flowcharts, charts, figures, schematics
- synthesis_expert → cross-document comparison, broad summaries, mixed content
- list_documents   → ONLY when user asks "what files/documents are available?"

FOLLOW-UP QUESTION HANDLING:
When the user's question contains words like "this", "that", "it", "the project",
"you mentioned", "above", "its name", "what you described", or refers to the
PREVIOUS assistant turn:
1. Read the most recent assistant message in the conversation history.
2. Set `context_summary` to a 1-2 sentence summary of what was discussed.
3. Set `search_query` to a short, self-contained phrase including the entity/topic.
4. Pick the appropriate `expert` (usually the same expert type as before).""",
)

EXPERTS = {
    "text_expert": text_expert,
    "visual_expert": visual_expert,
    "synthesis_expert": synthesis_expert,
}


# ════════════════════════════════════════════════════════════════
#  ADK RUNNERS + SESSION SERVICE
# ════════════════════════════════════════════════════════════════

APP_NAME = "enterprise_moe_rag"
USER_ID = "snti_user"

_session_service = InMemorySessionService()

_router_runner = Runner(
    app_name=APP_NAME,
    agent=router_agent,
    session_service=_session_service,
)

_expert_runners = {
    name: Runner(
        app_name=f"{APP_NAME}_{name}",
        agent=agent_obj,
        session_service=_session_service,
    )
    for name, agent_obj in EXPERTS.items()
}


# ════════════════════════════════════════════════════════════════
#  ASYNC INTERNALS (2-CALL FLOW)
# ════════════════════════════════════════════════════════════════

def _parse_route_decision(raw_text: str, fallback_query: str) -> RouteDecision:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    try:
        return RouteDecision.model_validate_json(cleaned)
    except Exception:
        return RouteDecision(
            expert="synthesis_expert",
            search_query=fallback_query,
            context_summary="",
        )


def _format_retrieved_context(search_result: dict) -> str:
    results = search_result.get("results") or []
    if not results:
        return search_result.get("message") or search_result.get("error") or "No relevant content found."
    lines = []
    for i, item in enumerate(results, 1):
        lines.append(
            f"[{i}] Source: {item.get('source', 'unknown')} | "
            f"Page: {item.get('page', '?')} | Type: {item.get('type', '')} | "
            f"Score: {item.get('score', '')}\n{item.get('content', '')}"
        )
    return "\n\n".join(lines)


async def _create_session_async() -> str:
    session = await _session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        state={},
    )
    return session.id


async def _run_router_async(question: str, session_id: str) -> RouteDecision:
    content = types.Content(role="user", parts=[types.Part(text=question)])
    async for event in _router_runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            raw = event.content.parts[0].text or ""
            return _parse_route_decision(raw, question)
    return RouteDecision(expert="synthesis_expert", search_query=question, context_summary="")


async def _run_expert_async(
    expert_name: str,
    question: str,
    search_result: dict,
    context_summary: str,
) -> str:
    expert_app = f"{APP_NAME}_{expert_name}"
    expert_session = await _session_service.create_session(
        app_name=expert_app,
        user_id=USER_ID,
        state={},
    )

    parts = []
    if context_summary.strip():
        parts.append(f"Context from previous answer: {context_summary.strip()}")
    parts.append(f"Retrieved document chunks:\n{_format_retrieved_context(search_result)}")
    parts.append(f"Question: {question}")
    prompt = "\n\n".join(parts)

    content = types.Content(role="user", parts=[types.Part(text=prompt)])
    runner = _expert_runners[expert_name]
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=expert_session.id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            return event.content.parts[0].text or ""
    return "The agent did not produce a response. Please try again."


async def _append_router_answer_async(session_id: str, answer_text: str) -> None:
    session = await _session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    if session is None:
        return
    event = Event(
        author="router",
        content=types.Content(role="model", parts=[types.Part(text=answer_text)]),
    )
    await _session_service.append_event(session=session, event=event)


async def _query_agent_async(question: str, session_id: str) -> str:
    # Generation call 1: ADK Router classifies query and builds search_query
    route = await _run_async_with_retry(
        lambda: _run_router_async(question, session_id)
    )

    if route.expert == "list_documents":
        docs_info = list_ingested_documents()
        docs = docs_info.get("documents", [])
        if docs:
            body = "Available documents in the knowledge base:\n" + "\n".join(
                f"- `{d}`" for d in docs
            )
        else:
            body = "No documents are currently ingested in the knowledge base."
        formatted = f"🔵 Text Expert\n\n{body}"
        await _append_router_answer_async(session_id, formatted)
        return formatted

    # Code performs retrieval (0 generation calls)
    if route.expert == "text_expert":
        search_result = search_text_chunks(route.search_query)
    elif route.expert == "visual_expert":
        search_result = search_image_chunks(route.search_query)
    else:
        search_result = search_all_chunks(route.search_query)

    # Generation call 2: Chosen ADK Expert answers directly
    answer_body = await _run_async_with_retry(
        lambda: _run_expert_async(
            route.expert,
            question,
            search_result,
            route.context_summary,
        )
    )

    badge = _EXPERT_BADGES.get(route.expert, "🟡 Synthesis Expert")
    formatted = f"{badge}\n\n{answer_body.strip()}"
    await _append_router_answer_async(session_id, formatted)
    return formatted


# ════════════════════════════════════════════════════════════════
#  SYNC WRAPPERS  (Streamlit-compatible)
# ════════════════════════════════════════════════════════════════

_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _run_async(coro):
    """Run a coroutine in a dedicated thread with its own event loop."""
    future = _executor.submit(asyncio.run, coro)
    return future.result()


def create_session() -> str:
    """Create a new ADK session and return its ID."""
    return _run_async(_create_session_async())


def query_agent(question: str, session_id: str) -> str:
    """Route a question through the ADK MoE router and return the final answer."""
    return _run_async(_query_agent_async(question, session_id))