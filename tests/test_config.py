import os

from rag_mcp_lab.config import load_dotenv


def test_load_dotenv_parses_and_does_not_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\n\nRAG_T_A=1\nexport RAG_T_B="two words"\nRAG_T_C=keep\nnot a pair\n', encoding="utf-8")
    monkeypatch.setenv("RAG_T_C", "shell")
    for k in ("RAG_T_A", "RAG_T_B"):
        monkeypatch.delenv(k, raising=False)
    load_dotenv(f)
    assert os.environ["RAG_T_A"] == "1"
    assert os.environ["RAG_T_B"] == "two words"
    assert os.environ["RAG_T_C"] == "shell"
    for k in ("RAG_T_A", "RAG_T_B"):
        monkeypatch.delenv(k)


def test_missing_file_is_ignored(tmp_path):
    load_dotenv(tmp_path / "nope.env")
