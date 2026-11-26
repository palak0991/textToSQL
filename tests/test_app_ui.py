"""Headless UI test: runs app.py with Streamlit's AppTest and a fake LLM (no API key, no network)."""
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from langchain_core.messages import AIMessage  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from core.chain import SQLResponse  # noqa: E402
from core.rag import KNOWLEDGE_DIR  # noqa: E402
from seed import seed  # noqa: E402


class FakeSQL:
    def invoke(self, _):
        return SQLResponse(can_answer=True, explanation="Orders per status.",
                           sql="SELECT status, COUNT(*) AS n FROM orders GROUP BY status")


class FakeChat:
    def with_structured_output(self, _schema):
        return FakeSQL()

    def invoke(self, _):
        return AIMessage(content="Most orders are delivered.")


def test_chat_flow_shows_result_rag_context_and_saves_example(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'ui.db'}"
    seed(url, n_customers=30, n_orders=120)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr("core.chain.build_llm", lambda s: FakeChat())
    # keep the real knowledge dir clean: point the retriever at a temp copy
    kdir = tmp_path / "knowledge"
    kdir.mkdir()
    for f in ("glossary.json", "examples.json"):
        shutil.copy(KNOWLEDGE_DIR / f, kdir / f)
    monkeypatch.setattr("core.rag.build_retriever.__defaults__", (True, kdir))

    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception

    at.chat_input[0].set_value("How many orders are there for each status?").run()
    assert not at.exception, at.exception
    assert any("Most orders are delivered" in m.value for m in at.markdown)
    assert any("Retrieved context" in e.label for e in at.expander)
    assert any("Path: retrieve" in c.value for c in at.caption)

    save = [b for b in at.button if "Save as a good example" in b.label]
    assert save, "feedback button missing"
    save[0].click().run()
    assert not at.exception, at.exception
    assert (kdir / "user_examples.json").exists()
