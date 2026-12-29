# ────────────────────────────────────────────────────────────────
#  api.py  –  FastAPI Backend for Multimodal Agentic RAG (MoE)
#  Run: uvicorn api:app --host 0.0.0.0 --port 8000
# ────────────────────────────────────────────────────────────────

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from agent import (
    GENERATION_MODEL,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    QuotaExhaustedError,
    create_session,
    delete_document,
    ingest_document,
    list_ingested_documents,
    query_agent,
    sanitize_user_id,
)

app = FastAPI(
    title="SNTI Multimodal Agentic RAG API",
    version="1.0.0",
    description="FastAPI backend for document ingestion, management, and ADK MoE chat.",
)


class SessionRequest(BaseModel):
    user_id: str = "snti_user"


class ChatRequest(BaseModel):
    question: str = Field(..., description="User question")
    session_id: str | None = Field(default=None, description="Existing ADK session ID")
    user_id: str = Field(default="snti_user", description="User/workspace ID")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": GENERATION_MODEL,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/sessions")
def new_session(req: SessionRequest):
    uid = sanitize_user_id(req.user_id)
    sid = create_session(user_id=uid)
    return {"session_id": sid, "user_id": uid}


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    user_id: str = Form("snti_user"),
):
    uid = sanitize_user_id(user_id)
    filename = Path(file.filename or "document").name
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext not in {"pdf", "pptx", "docx"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: pdf, pptx, docx.",
        )

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File '{filename}' ({len(data) / (1024 * 1024):.1f} MB) exceeds "
                f"the {MAX_UPLOAD_MB:.0f} MB upload limit."
            ),
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        report = ingest_document(tmp_path, doc_name=filename, user_id=uid)
        return report
    except QuotaExhaustedError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/list")
@app.get("/documents")
def list_documents(user_id: str = Query("snti_user")):
    uid = sanitize_user_id(user_id)
    try:
        return list_ingested_documents(user_id=uid)
    except QuotaExhaustedError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/delete")
@app.delete("/documents/{doc_id}")
def remove_document(
    doc_id: str,
    user_id: str = Query("snti_user"),
):
    uid = sanitize_user_id(user_id)
    res = delete_document(doc_id=doc_id, user_id=uid)
    if not res.get("deleted"):
        raise HTTPException(status_code=500, detail=res.get("error", "Delete failed"))
    return res


@app.post("/chat")
def chat(req: ChatRequest):
    uid = sanitize_user_id(req.user_id)
    sid = req.session_id or create_session(user_id=uid)
    try:
        answer = query_agent(req.question, sid, user_id=uid)
        return {"answer": answer, "session_id": sid, "user_id": uid}
    except QuotaExhaustedError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        err = str(e)
        if any(x in err for x in ("503", "UNAVAILABLE", "high demand", "temporarily unavailable")):
            raise HTTPException(status_code=503, detail=err)
        raise HTTPException(status_code=500, detail=err)
