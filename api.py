# ────────────────────────────────────────────────────────────────
#  api.py  –  FastAPI Backend for Multimodal Agentic RAG (MoE)
#  Run: uvicorn api:app --host 0.0.0.0 --port 8000
# ────────────────────────────────────────────────────────────────

import asyncio
import base64
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from agent import (
    CACHE_DIR,
    GENERATION_MODEL,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    QuotaExhaustedError,
    create_session,
    delete_document,
    ensure_session,
    ingest_document,
    list_ingested_documents,
    query_agent_with_session,
    sanitize_user_id,
)

app = FastAPI(
    title="DocuSteel AI — Multimodal Agentic RAG API",
    version="1.1.0",
    description="FastAPI backend for document ingestion, management, auth, and ADK MoE chat (built at Tata Steel SNTI).",
)

# ── Simple Auth (PBKDF2 + HMAC-SHA256 Bearer Tokens) ──────────────
_AUTH_SECRET = os.getenv("AUTH_SECRET") or secrets.token_hex(32)
_TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", str(60 * 60 * 24 * 7)))
_USERS_LOCK = threading.Lock()


def _users_file() -> Path:
    return CACHE_DIR / "users.json"


def _load_users() -> dict:
    path = _users_file()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_users(users: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _users_file().write_text(json.dumps(users, indent=2), encoding="utf-8")


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt_val = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 100_000)
    return salt_val, dk.hex()


def _verify_password(password: str, salt: str, expected_hash: str) -> bool:
    _, computed = _hash_password(password, salt=salt)
    return hmac.compare_digest(computed, expected_hash)


def _create_token(username: str) -> str:
    payload = {"sub": username, "exp": int(time.time()) + _TOKEN_TTL_SECONDS}
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii").rstrip("=")
    sig = hmac.new(_AUTH_SECRET.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def _verify_token(token: str) -> str:
    try:
        payload_b64, sig = token.split(".", 1)
        expected_sig = hmac.new(
            _AUTH_SECRET.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("Invalid signature")
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        sub = payload.get("sub")
        if not sub:
            raise ValueError("Missing subject")
        return sub
    except Exception as e:
        raise HTTPException(status_code=401, detail="Invalid or expired authentication token.") from e


def get_current_user(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required.")
    token = authorization.split(" ", 1)[1].strip()
    return _verify_token(token)


# ── Schemas ───────────────────────────────────────────────────────
class AuthRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class ChatRequest(BaseModel):
    question: str = Field(..., description="User question")
    session_id: str | None = Field(default=None, description="Existing ADK session ID")


# ── Public Endpoints ──────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": GENERATION_MODEL,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/auth/register")
def register(req: AuthRequest):
    username = sanitize_user_id(req.username)
    if len(username) < 2:
        raise HTTPException(status_code=400, detail="Username must be at least 2 valid characters.")
    with _USERS_LOCK:
        users = _load_users()
        if username in users:
            raise HTTPException(status_code=409, detail="Username already exists.")
        salt, pw_hash = _hash_password(req.password)
        users[username] = {"salt": salt, "hash": pw_hash}
        _save_users(users)
    return {"access_token": _create_token(username), "username": username}


@app.post("/auth/login")
def login(req: AuthRequest):
    username = sanitize_user_id(req.username)
    with _USERS_LOCK:
        users = _load_users()
        record = users.get(username)
    if not record or not _verify_password(req.password, record["salt"], record["hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return {"access_token": _create_token(username), "username": username}


@app.get("/auth/me")
def me(current_user: str = Depends(get_current_user)):
    return {"username": current_user}


# ── Protected Endpoints (scoped strictly to current_user) ─────────
@app.post("/sessions")
async def new_session(current_user: str = Depends(get_current_user)):
    sid = await asyncio.to_thread(create_session, user_id=current_user)
    return {"session_id": sid, "user_id": current_user}


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user),
):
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
        # Run ingestion in a worker thread so it never blocks the FastAPI event loop
        report = await asyncio.to_thread(
            ingest_document,
            tmp_path,
            doc_name=filename,
            user_id=current_user,
        )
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
async def list_documents(current_user: str = Depends(get_current_user)):
    try:
        return await asyncio.to_thread(list_ingested_documents, user_id=current_user)
    except QuotaExhaustedError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/delete")
@app.delete("/documents/{doc_id}")
async def remove_document(
    doc_id: str,
    current_user: str = Depends(get_current_user),
):
    res = await asyncio.to_thread(delete_document, doc_id=doc_id, user_id=current_user)
    if not res.get("deleted"):
        raise HTTPException(status_code=500, detail=res.get("error", "Delete failed"))
    return res


@app.post("/chat")
async def chat(
    req: ChatRequest,
    current_user: str = Depends(get_current_user),
):
    try:
        sid = await asyncio.to_thread(ensure_session, req.session_id, user_id=current_user)
        answer, active_sid = await asyncio.to_thread(
            query_agent_with_session,
            req.question,
            sid,
            user_id=current_user,
        )
        return {"answer": answer, "session_id": active_sid, "user_id": current_user}
    except QuotaExhaustedError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:
        err = str(e)
        if any(x in err for x in ("503", "UNAVAILABLE", "high demand", "temporarily unavailable")):
            raise HTTPException(status_code=503, detail=err)
        raise HTTPException(status_code=500, detail=err)
