# ────────────────────────────────────────────────────────────────
#  app.py  –  Streamlit UI for Multimodal Agentic RAG (MoE)
#  Calls only the FastAPI backend (api.py).
#  Run: python -m streamlit run app.py
# ────────────────────────────────────────────────────────────────

import html
import os
import re
import time

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)


def _auth_headers(token: str | None) -> dict[str, str]:
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _extract_error_detail(resp: httpx.Response) -> str:
    if resp.headers.get("content-type", "").startswith("application/json"):
        return str(resp.json().get("detail", resp.text))
    return resp.text


# ── API Client Helpers ───────────────────────────────────────────
def api_login(username: str, password: str) -> dict:
    resp = httpx.post(
        f"{API_BASE_URL}/auth/login",
        json={"username": username, "password": password},
        timeout=15.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(_extract_error_detail(resp))
    return resp.json()


def api_register(username: str, password: str) -> dict:
    resp = httpx.post(
        f"{API_BASE_URL}/auth/register",
        json={"username": username, "password": password},
        timeout=15.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(_extract_error_detail(resp))
    return resp.json()


def api_create_session(token: str | None) -> str | None:
    if not token:
        return None
    try:
        resp = httpx.post(
            f"{API_BASE_URL}/sessions",
            headers=_auth_headers(token),
            timeout=15.0,
        )
        resp.raise_for_status()
        return resp.json().get("session_id")
    except Exception:
        return None


def api_upload_document(filename: str, data: bytes, token: str) -> dict:
    resp = httpx.post(
        f"{API_BASE_URL}/upload",
        headers=_auth_headers(token),
        files={"file": (filename, data)},
        timeout=300.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {_extract_error_detail(resp)}")
    return resp.json()


def api_list_documents(token: str) -> dict:
    resp = httpx.get(
        f"{API_BASE_URL}/documents",
        headers=_auth_headers(token),
        timeout=30.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {_extract_error_detail(resp)}")
    return resp.json()


def api_delete_document(doc_id: str, token: str) -> dict:
    resp = httpx.delete(
        f"{API_BASE_URL}/documents/{doc_id}",
        headers=_auth_headers(token),
        timeout=30.0,
    )
    if resp.status_code >= 400:
        return {"deleted": False, "error": _extract_error_detail(resp)}
    return resp.json()


def api_chat(question: str, session_id: str | None, token: str) -> dict:
    resp = httpx.post(
        f"{API_BASE_URL}/chat",
        headers=_auth_headers(token),
        json={"question": question, "session_id": session_id},
        timeout=120.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {_extract_error_detail(resp)}")
    return resp.json()


# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="SNTI Document Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .badge-text   { background:#1E88E5;color:#fff;padding:3px 12px;border-radius:12px;font-size:0.75rem;font-weight:700;display:inline-block;margin-bottom:8px; }
    .badge-visual { background:#43A047;color:#fff;padding:3px 12px;border-radius:12px;font-size:0.75rem;font-weight:700;display:inline-block;margin-bottom:8px; }
    .badge-synth  { background:#F9A825;color:#fff;padding:3px 12px;border-radius:12px;font-size:0.75rem;font-weight:700;display:inline-block;margin-bottom:8px; }
    section[data-testid="stSidebar"] { min-width:280px; max-width:300px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════
#  BADGE EXTRACTION & HTML SAFETY
# ════════════════════════════════════════════════════════════════

_BADGES = [
    ("🔵 Text Expert", "badge-text"),
    ("🟢 Visual Expert", "badge-visual"),
    ("🟡 Synthesis Expert", "badge-synth"),
]

_EMPTY_REPLY_FALLBACK = "The agent did not produce a response. Please try again."


def _extract_badge(raw: str | None) -> tuple[str, str]:
    """Return (badge_html, escaped_answer_body) from a raw router response."""
    text = (raw or "").strip()
    if not text:
        return "", _EMPTY_REPLY_FALLBACK

    for label, css in _BADGES:
        if not text.startswith(label):
            continue
        remainder = text[len(label):]
        remainder = re.sub(r"^[\s|]+", "", remainder).strip()
        badge_html = f'<span class="{css}">{html.escape(label)}</span><br>'
        safe_body = html.escape(remainder) if remainder else _EMPTY_REPLY_FALLBACK
        return badge_html, safe_body

    return "", html.escape(text)


def _stream_words(text: str, delay: float = 0.035):
    """Yield text word by word to create a typewriter streaming effect."""
    words = text.split(" ")
    if len(words) > 300:
        delay = delay / 2
    for i, word in enumerate(words):
        yield word + (" " if i < len(words) - 1 else "")
        time.sleep(delay)


def _reset_user_state():
    st.session_state.auth_token = None
    st.session_state.username = None
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.ingested = []
    st.session_state.kb_documents = []


# ── Session state initialization ─────────────────────────────────
for key, default in [
    ("auth_token", None),
    ("username", None),
    ("session_id", None),
    ("messages", []),
    ("ingested", []),
    ("kb_documents", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏭 SNTI Doc Intelligence")
    st.caption("Multimodal Agentic RAG · Mixture of Experts")
    st.divider()

    # ── Authentication ──────────────────────────────────────────
    if not st.session_state.auth_token:
        st.subheader("🔐 Account Login")
        auth_mode = st.radio("Mode", ["Sign In", "Create Account"], horizontal=True, label_visibility="collapsed")
        uname = st.text_input("Username", placeholder="e.g. alice")
        pwd = st.text_input("Password", type="password", placeholder="Min 4 characters")
        if st.button(auth_mode, use_container_width=True, type="primary"):
            try:
                if auth_mode == "Sign In":
                    res = api_login(uname, pwd)
                else:
                    res = api_register(uname, pwd)
                st.session_state.auth_token = res["access_token"]
                st.session_state.username = res["username"]
                st.session_state.session_id = api_create_session(res["access_token"])
                st.session_state.messages = []
                st.session_state.ingested = []
                st.session_state.kb_documents = []
                st.rerun()
            except Exception as e:
                st.error(f"Authentication failed: {e}")
    else:
        st.subheader(f"👤 {st.session_state.username}")
        if st.button("🚪 Logout", use_container_width=True):
            _reset_user_state()
            st.rerun()

        st.divider()

        # ── Upload & ingest ─────────────────────────────────────
        st.subheader("📁 Upload Documents")
        st.caption(f"PDF, PPTX, or DOCX (max {MAX_UPLOAD_MB:.0f} MB per file)")
        uploaded_files = st.file_uploader(
            "PDF, PPTX, or DOCX",
            type=["pdf", "pptx", "docx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            if st.button("⚙️ Ingest Documents", use_container_width=True, type="primary"):
                progress = st.progress(0, text="Starting…")
                any_ingested = False
                for idx, uf in enumerate(uploaded_files):
                    progress.progress(idx / len(uploaded_files), text=f"Processing {uf.name}…")
                    if uf.size > MAX_UPLOAD_BYTES:
                        st.error(
                            f"✗ {uf.name}: file size ({uf.size / (1024 * 1024):.1f} MB) "
                            f"exceeds {MAX_UPLOAD_MB:.0f} MB limit."
                        )
                        continue

                    try:
                        report = api_upload_document(
                            uf.name,
                            uf.read(),
                            token=st.session_state.auth_token,
                        )
                        status = (report or {}).get("status", "failed")
                        if status == "success":
                            if uf.name not in st.session_state.ingested:
                                st.session_state.ingested.append(uf.name)
                            if uf.name not in st.session_state.kb_documents:
                                st.session_state.kb_documents.append(uf.name)
                            any_ingested = True
                            st.success(
                                f"✓ {uf.name} ({report['text_chunks']} text, "
                                f"{report['images_described']} images)"
                            )
                        elif status == "partial":
                            if uf.name not in st.session_state.ingested:
                                st.session_state.ingested.append(uf.name)
                            if uf.name not in st.session_state.kb_documents:
                                st.session_state.kb_documents.append(uf.name)
                            any_ingested = True
                            st.warning(
                                f"⚠️ {uf.name} partially ingested "
                                f"({report['vectors_upserted']} vectors saved; "
                                f"{report['text_failed']} text failed, "
                                f"{report['images_failed']} images failed)"
                            )
                        else:
                            errs = "; ".join((report or {}).get("errors") or ["Unknown error"])
                            st.error(f"✗ {uf.name} failed: {errs}")
                    except Exception as e:
                        if "HTTP 401" in str(e):
                            _reset_user_state()
                            st.rerun()
                        st.error(f"✗ {uf.name}: {e}")
                progress.progress(1.0, text="Done!")

                if any_ingested:
                    st.session_state.messages = []
                    st.session_state.session_id = api_create_session(st.session_state.auth_token)
                    st.toast("📄 Document(s) ingested — conversation reset.", icon="✅")
                    st.rerun()

        st.divider()

        # ── Knowledge base ──────────────────────────────────────
        st.subheader("📋 Knowledge Base")
        if st.button("Refresh document list", use_container_width=True):
            with st.spinner("Fetching…"):
                try:
                    result = api_list_documents(st.session_state.auth_token)
                    st.session_state.kb_documents = result.get("documents", [])
                except Exception as e:
                    if "HTTP 401" in str(e):
                        _reset_user_state()
                        st.rerun()
                    st.error(f"Failed to list documents: {e}")

        if st.session_state.kb_documents:
            st.caption(f"{len(st.session_state.kb_documents)} document(s) for `{st.session_state.username}`:")
            for doc in list(st.session_state.kb_documents):
                col_name, col_del = st.columns([4, 1])
                col_name.markdown(f"• `{doc}`")
                if col_del.button("🗑️", key=f"del_{doc}", help=f"Delete {doc}"):
                    res = api_delete_document(doc, token=st.session_state.auth_token)
                    if res.get("deleted"):
                        st.session_state.kb_documents = [
                            d for d in st.session_state.kb_documents if d != doc
                        ]
                        st.session_state.ingested = [
                            d for d in st.session_state.ingested if d != doc
                        ]
                        st.toast(f"Deleted {doc}", icon="🗑️")
                        st.rerun()
                    else:
                        st.error(f"Delete failed: {res.get('error', 'Unknown error')}")
        else:
            st.info("No documents loaded. Click Refresh or ingest a file.")

        if st.session_state.ingested:
            st.caption("Ingested this session:")
            for name in st.session_state.ingested:
                st.markdown(f"• `{name}`")

        st.divider()

        # ── Controls ────────────────────────────────────────────
        st.subheader("⚙️ Controls")
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = api_create_session(st.session_state.auth_token)
            st.rerun()

        st.divider()
        st.subheader("Expert legend")
        st.markdown(
            "🔵 **Text Expert** — prose & written content  \n"
            "🟢 **Visual Expert** — diagrams & figures  \n"
            "🟡 **Synthesis Expert** — cross-document analysis"
        )


# ════════════════════════════════════════════════════════════════
#  MAIN CHAT AREA
# ════════════════════════════════════════════════════════════════
st.title("Ask your documents")
st.caption(
    "The router classifies your query and delegates to the right expert. "
    "Follow-up questions are automatically given context from previous answers."
)

if not st.session_state.auth_token:
    st.info("👈 Please **Sign In** or **Create Account** in the sidebar to upload and query your private documents.")
    st.stop()

# ── Render history ───────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("badge_html"):
            st.markdown(msg["badge_html"], unsafe_allow_html=True)
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────────
if prompt := st.chat_input("Ask anything about your uploaded documents…"):

    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "badge_html": "", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Routing to expert…"):
            try:
                res = api_chat(
                    prompt,
                    st.session_state.session_id,
                    token=st.session_state.auth_token,
                )
                st.session_state.session_id = res.get("session_id") or st.session_state.session_id
                raw_answer = res.get("answer", "")
                badge_html, answer_body = _extract_badge(raw_answer)
                error_display = None
            except Exception as e:
                err = str(e)
                badge_html, answer_body = "", ""
                if "HTTP 401" in err:
                    _reset_user_state()
                    st.rerun()
                elif "Daily Gemini API quota is exhausted" in err or "HTTP 429" in err:
                    error_display = (
                        "🚫 **Daily AI quota exhausted.** "
                        "Requests were stopped immediately to avoid wasted retries — please try again tomorrow or check your API quota."
                    )
                elif any(x in err for x in ["503", "UNAVAILABLE", "high demand",
                                           "temporarily unavailable",
                                           "RESOURCE_EXHAUSTED", "quota"]):
                    error_display = (
                        "⚠️ **The AI model is temporarily overloaded.** "
                        "This usually clears in 30–60 seconds — please try again."
                    )
                else:
                    error_display = f"❌ **Unexpected error:** {html.escape(err)}"

        if error_display:
            st.markdown(error_display)
            saved_badge, saved_body = "", error_display
        else:
            if badge_html:
                st.markdown(badge_html, unsafe_allow_html=True)
            streamed = st.write_stream(_stream_words(answer_body))
            saved_badge, saved_body = badge_html, (streamed or answer_body)

    st.session_state.messages.append(
        {"role": "assistant", "badge_html": saved_badge, "content": saved_body}
    )