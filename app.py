# ────────────────────────────────────────────────────────────────
#  app.py  –  Streamlit UI for Multimodal Agentic RAG (MoE)
#  Run: python -m streamlit run app.py
# ────────────────────────────────────────────────────────────────

import html
import os
import re
import tempfile
import time

import streamlit as st

from agent import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    create_session,
    delete_document,
    ingest_document,
    list_ingested_documents,
    query_agent,
    sanitize_user_id,
)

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


# ── Session state initialization ─────────────────────────────────
if "user_id" not in st.session_state:
    st.session_state.user_id = "snti_user"

if "session_id" not in st.session_state:
    st.session_state.session_id = create_session(user_id=st.session_state.user_id)

if "messages" not in st.session_state:
    # Each message: {"role": "user"|"assistant", "badge_html": str, "content": str}
    st.session_state.messages = []

if "ingested" not in st.session_state:
    st.session_state.ingested = []

if "kb_documents" not in st.session_state:
    st.session_state.kb_documents = []


# ════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🏭 SNTI Doc Intelligence")
    st.caption("Multimodal Agentic RAG · Mixture of Experts")
    st.divider()

    # ── User / Workspace isolation ──────────────────────────────
    st.subheader("👤 Workspace / User")
    entered_user = st.text_input(
        "User ID",
        value=st.session_state.user_id,
        help="Documents and chat history are isolated per User ID.",
        label_visibility="collapsed",
    )
    normalized_user = sanitize_user_id(entered_user)
    if normalized_user != st.session_state.user_id:
        st.session_state.user_id = normalized_user
        st.session_state.messages = []
        st.session_state.ingested = []
        st.session_state.kb_documents = []
        st.session_state.session_id = create_session(user_id=normalized_user)
        st.rerun()

    st.divider()

    # ── Upload & ingest ─────────────────────────────────────────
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

                ext = uf.name.rsplit(".", 1)[-1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name
                try:
                    report = ingest_document(
                        tmp_path,
                        doc_name=uf.name,
                        user_id=st.session_state.user_id,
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
                    st.error(f"✗ {uf.name}: {e}")
                finally:
                    os.unlink(tmp_path)
            progress.progress(1.0, text="Done!")

            if any_ingested:
                st.session_state.messages = []
                st.session_state.session_id = create_session(user_id=st.session_state.user_id)
                st.toast("📄 Document(s) ingested — conversation reset.", icon="✅")
                st.rerun()

    st.divider()

    # ── Knowledge base ──────────────────────────────────────────
    st.subheader("📋 Knowledge Base")
    if st.button("Refresh document list", use_container_width=True):
        with st.spinner("Fetching…"):
            result = list_ingested_documents(user_id=st.session_state.user_id)
        st.session_state.kb_documents = result.get("documents", [])

    if st.session_state.kb_documents:
        st.caption(f"{len(st.session_state.kb_documents)} document(s) in `{st.session_state.user_id}`:")
        for doc in list(st.session_state.kb_documents):
            col_name, col_del = st.columns([4, 1])
            col_name.markdown(f"• `{doc}`")
            if col_del.button("🗑️", key=f"del_{doc}", help=f"Delete {doc}"):
                res = delete_document(doc, user_id=st.session_state.user_id)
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

    # ── Controls ────────────────────────────────────────────────
    st.subheader("⚙️ Controls")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = create_session(user_id=st.session_state.user_id)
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
                raw_answer = query_agent(
                    prompt,
                    st.session_state.session_id,
                    user_id=st.session_state.user_id,
                )
                badge_html, answer_body = _extract_badge(raw_answer)
                error_display = None
            except Exception as e:
                err = str(e)
                badge_html, answer_body = "", ""
                if "Daily Gemini API quota is exhausted" in err or "QuotaExhaustedError" in type(e).__name__:
                    error_display = (
                        "🚫 **Daily AI quota exhausted.** "
                        "Requests were stopped immediately to avoid wasted retries — please try again tomorrow or check your API quota."
                    )
                elif any(x in err for x in ["503", "UNAVAILABLE", "high demand",
                                           "temporarily unavailable", "429",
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