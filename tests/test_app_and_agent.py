import ast
import asyncio
import io
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from docx import Document
from fastapi.testclient import TestClient
from google.adk.agents import Agent
from google.genai import types
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

os.environ.setdefault("GOOGLE_API_KEY", "test-key")
os.environ.setdefault("PINECONE_API_KEY", "test-pinecone")

import agent  # noqa: E402
import api  # noqa: E402
import app  # noqa: E402


def _make_png_bytes(width: int, height: int, noisy: bool = False) -> bytes:
    img = Image.new("RGB", (width, height), color=(10, 20, 30))
    if noisy:
        rng = random.Random(42)
        img.putdata(
            [(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)) for _ in range(width * height)]
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_model_and_adk_agents():
    assert agent.GENERATION_MODEL != "gemini-2.5-flash"
    assert isinstance(agent.router_agent, Agent)
    assert set(agent.EXPERTS.keys()) == {"text_expert", "visual_expert", "synthesis_expert"}
    assert all(isinstance(a, Agent) for a in agent.EXPERTS.values())


def test_two_call_flow_per_call_retry_and_followup_session():
    router_calls = 0
    expert_calls = 0
    pinecone_calls = 0

    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1] * 768)]
    )
    mock_index = MagicMock()

    def fake_query(**kwargs):
        nonlocal pinecone_calls
        pinecone_calls += 1
        return SimpleNamespace(
            matches=[
                SimpleNamespace(
                    score=0.95,
                    metadata={
                        "source": "doc.pdf",
                        "page": 2,
                        "type": "text",
                        "content": "Fixxo is an agentic complaint management app.",
                    },
                )
            ]
        )

    mock_index.query.side_effect = fake_query

    async def fake_router_run(user_id, session_id, new_message):
        nonlocal router_calls
        router_calls += 1
        yield SimpleNamespace(
            is_final_response=lambda: True,
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=json.dumps(
                            {
                                "expert": "text_expert",
                                "search_query": "Fixxo project",
                                "context_summary": "",
                            }
                        )
                    )
                ],
            ),
        )

    async def fake_expert_run(user_id, session_id, new_message):
        nonlocal expert_calls
        expert_calls += 1
        if expert_calls == 1:
            raise RuntimeError("503 UNAVAILABLE: high demand")
        yield SimpleNamespace(
            is_final_response=lambda: True,
            content=types.Content(
                role="model",
                parts=[types.Part(text="The project is Fixxo. [Source: doc.pdf, Page: 2]")],
            ),
        )

    with (
        patch.object(agent, "client", mock_client),
        patch.object(agent, "index", mock_index),
        patch.object(agent._router_runner, "run_async", side_effect=fake_router_run),
        patch.object(agent._expert_runners["text_expert"], "run_async", side_effect=fake_expert_run),
        patch("asyncio.sleep", return_value=None),
    ):
        sid = agent.create_session(user_id="alice")
        ans = agent.query_agent("What is Fixxo?", sid, user_id="alice")

        assert ans.startswith("🔵 Text Expert\n\n")
        assert "Fixxo" in ans
        assert router_calls == 1
        assert pinecone_calls == 1
        assert expert_calls == 2

        sess = asyncio.run(
            agent._session_service.get_session(
                app_name=agent.APP_NAME, user_id="alice", session_id=sid
            )
        )
        assert any(
            ev.content and ev.content.role == "model" and "Fixxo" in (ev.content.parts[0].text or "")
            for ev in sess.events
        )


def test_daily_quota_stops_immediately():
    attempts = 0

    def fail_daily():
        nonlocal attempts
        attempts += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel")

    with pytest.raises(agent.QuotaExhaustedError):
        agent._call_with_retry(fail_daily, max_attempts=3, base_delay=0.01)
    assert attempts == 1


def test_image_filtering_and_description_cache(tmp_path):
    icon_bytes = _make_png_bytes(32, 32, noisy=False)
    assert not agent.is_valid_content_image(icon_bytes)

    diagram_bytes = _make_png_bytes(200, 200, noisy=True)
    assert len(diagram_bytes) >= 5000
    assert agent.is_valid_content_image(diagram_bytes)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="Flowchart description")

    with patch.object(agent, "CACHE_DIR", tmp_path), patch.object(agent, "client", mock_client):
        d1 = agent.describe_image(diagram_bytes, "png")
        d2 = agent.describe_image(diagram_bytes, "png")
        assert d1 == "Flowchart description"
        assert d2 == "Flowchart description"
        assert mock_client.models.generate_content.call_count == 1


def test_stable_ascii_ids_and_tables_diagrams(tmp_path):
    vid1 = agent.make_vector_id("résumé 🚀.pdf", "text", 1, 0, "abcdef1234567890")
    vid2 = agent.make_vector_id("résumé 🚀.pdf", "text", 1, 0, "abcdef1234567890")
    assert vid1 == vid2
    assert vid1.isascii()

    docx_path = tmp_path / "sample.docx"
    d = Document()
    d.add_paragraph(" ".join([f"word{i}" for i in range(300)]))
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text, tbl.cell(0, 1).text = "Metric", "Value"
    tbl.cell(1, 0).text, tbl.cell(1, 1).text = "Yield", "99%"
    d.save(docx_path)

    texts, _ = agent.extract_from_docx(str(docx_path))
    assert "| Metric | Value |" in texts[0]["text"]
    assert "| Yield | 99% |" in texts[0]["text"]

    pptx_path = tmp_path / "sample.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    t_shape = slide.shapes.add_table(2, 2, Inches(1), Inches(1), Inches(4), Inches(1)).table
    t_shape.cell(0, 0).text, t_shape.cell(0, 1).text = "Step", "Owner"
    t_shape.cell(1, 0).text, t_shape.cell(1, 1).text = "Cast", "SNTI"
    grp = slide.shapes.add_group_shape()
    b1 = grp.shapes.add_shape(1, Inches(1), Inches(3), Inches(1), Inches(1))
    b1.text = "Start"
    b2 = grp.shapes.add_shape(1, Inches(3), Inches(3), Inches(1), Inches(1))
    b2.text = "End"
    prs.save(pptx_path)

    p_texts, _ = agent.extract_from_pptx(str(pptx_path))
    assert "| Step | Owner |" in p_texts[0]["text"]
    assert "[Diagram Group]" in p_texts[0]["text"]
    assert "Start -> End" in p_texts[0]["text"]


def test_full_chunks_user_isolation_delete_and_limits(tmp_path):
    mock_index = MagicMock()
    mock_index.query.return_value = SimpleNamespace(matches=[])

    docx_path = tmp_path / "long.docx"
    d = Document()
    d.add_paragraph(" ".join([f"token{i}" for i in range(400)]))
    d.save(docx_path)

    with (
        patch.object(agent, "index", mock_index),
        patch.object(agent, "get_embedding", return_value=[0.1] * 768),
    ):
        rep = agent.ingest_document(str(docx_path), doc_name="long.docx", user_id="Alice!")
        assert rep["status"] == "success"
        assert rep["user_id"] == "Alice"
        upserted = mock_index.upsert.call_args.kwargs["vectors"][0]
        assert len(upserted["metadata"]["content"]) > 1000
        assert mock_index.upsert.call_args.kwargs["namespace"] == "Alice"

        agent.search_text_chunks("token", user_id="bob")
        assert mock_index.query.call_args.kwargs["namespace"] == "bob"

        del_res = agent.delete_document("long.docx", user_id="Alice!")
        assert del_res["deleted"] is True
        assert mock_index.delete.call_args.kwargs["namespace"] == "Alice"

    with patch.object(agent, "MAX_UPLOAD_BYTES", 50), patch.object(agent, "MAX_UPLOAD_MB", 0.00005):
        rep_big = agent.ingest_document(str(docx_path), doc_name="long.docx", user_id="Alice")
        assert rep_big["status"] == "failed"
        assert any("exceeds" in e for e in rep_big["errors"])


def test_empty_reply_and_html_escaping():
    assert "Please enter a question" in agent.query_agent("   ", "sid-1")
    _, body_empty = app._extract_badge("")
    assert body_empty == app._EMPTY_REPLY_FALLBACK

    badge, body_xss = app._extract_badge("🔵 Text Expert\n\n<script>alert(1)</script>")
    assert "badge-text" in badge
    assert "<script>" not in body_xss
    assert "&lt;script&gt;" in body_xss


def test_auto_session_creation_when_missing():
    ans, new_sid = agent.query_agent_with_session("   ", session_id="non-existent-sid", user_id="alice")
    assert new_sid and new_sid != "non-existent-sid"
    assert "Please enter a question" in ans

    ensured = agent.ensure_session("missing-id-xyz", user_id="alice")
    assert ensured != "missing-id-xyz"
    assert agent.ensure_session(ensured, user_id="alice") == ensured


def test_streamlit_decoupled_and_fastapi_auth_and_endpoints(tmp_path):
    tree = ast.parse(Path("app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "agent" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "agent"

    with patch("api.CACHE_DIR", tmp_path):
        tc = TestClient(api.app)
        assert tc.get("/health").status_code == 200

        # Unauthenticated requests must be rejected
        assert tc.get("/documents").status_code == 401
        assert tc.post("/chat", json={"question": "Hi"}).status_code == 401

        # Register & login as alice and bob
        r_reg_a = tc.post("/auth/register", json={"username": "alice", "password": "secret1"})
        assert r_reg_a.status_code == 200
        alice_token = r_reg_a.json()["access_token"]
        alice_hdr = {"Authorization": f"Bearer {alice_token}"}

        r_reg_b = tc.post("/auth/register", json={"username": "bob", "password": "secret2"})
        assert r_reg_b.status_code == 200
        bob_token = r_reg_b.json()["access_token"]
        bob_hdr = {"Authorization": f"Bearer {bob_token}"}

        # Wrong password rejected
        assert tc.post("/auth/login", json={"username": "alice", "password": "wrong"}).status_code == 401

        # Upload scoped strictly to authenticated user
        with patch(
            "api.ingest_document",
            return_value={
                "source": "doc.pdf",
                "status": "success",
                "text_chunks": 1,
                "images_described": 0,
                "vectors_upserted": 1,
                "text_failed": 0,
                "images_failed": 0,
                "errors": [],
            },
        ) as m_ing:
            r_up = tc.post(
                "/upload",
                headers=alice_hdr,
                files={"file": ("doc.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")},
            )
            assert r_up.status_code == 200
            assert m_ing.call_args.kwargs["user_id"] == "alice"

        # Bob's list/delete always passes user_id="bob", never "alice"
        with patch(
            "api.list_ingested_documents",
            return_value={"documents": [], "count": 0, "user_id": "bob"},
        ) as m_list:
            assert tc.get("/documents", headers=bob_hdr).status_code == 200
            assert m_list.call_args.kwargs["user_id"] == "bob"

        with patch(
            "api.delete_document",
            return_value={"deleted": True, "source": "doc.pdf", "user_id": "bob"},
        ) as m_del:
            assert tc.delete("/documents/doc.pdf", headers=bob_hdr).json()["deleted"] is True
            assert m_del.call_args.kwargs["user_id"] == "bob"

        # Chat auto-creates session if missing and returns active session_id
        with (
            patch("api.ensure_session", return_value="auto-sess-99") as m_ens,
            patch("api.query_agent_with_session", return_value=("🔵 Text Expert\n\nAnswer.", "auto-sess-99")),
        ):
            r_chat = tc.post(
                "/chat",
                headers=alice_hdr,
                json={"question": "Hi", "session_id": "stale-sid"},
            )
            assert r_chat.status_code == 200
            assert r_chat.json()["session_id"] == "auto-sess-99"
            assert m_ens.call_args.kwargs["user_id"] == "alice"


def test_upload_does_not_block_event_loop(tmp_path):
    import threading
    import time

    import httpx

    started = threading.Event()
    release = threading.Event()

    def slow_ingest(*args, **kwargs):
        started.set()
        release.wait(timeout=5.0)
        return {
            "source": "slow.pdf",
            "status": "success",
            "text_chunks": 1,
            "images_described": 0,
            "vectors_upserted": 1,
            "text_failed": 0,
            "images_failed": 0,
            "errors": [],
        }

    async def _run():
        with patch("api.CACHE_DIR", tmp_path), patch("api.ingest_document", side_effect=slow_ingest):
            transport = httpx.ASGITransport(app=api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_reg = await client.post("/auth/register", json={"username": "alice", "password": "secret1"})
                hdr = {"Authorization": f"Bearer {r_reg.json()['access_token']}"}

                upload_task = asyncio.create_task(
                    client.post(
                        "/upload",
                        headers=hdr,
                        files={"file": ("slow.pdf", b"%PDF-1.4", "application/pdf")},
                    )
                )
                # Wait until slow_ingest is actively blocking inside worker thread
                for _ in range(50):
                    if started.is_set():
                        break
                    await asyncio.sleep(0.02)
                assert started.is_set()

                # /health must still respond immediately while upload is in progress
                t0 = time.monotonic()
                r_health = await client.get("/health")
                elapsed = time.monotonic() - t0
                assert r_health.status_code == 200
                assert elapsed < 0.5

                release.set()
                r_up = await upload_task
                assert r_up.status_code == 200

    asyncio.run(_run())
