import io
import sys

from rag_mcp_lab import cli, config


def test_run_p8_on_a_cp1252_console(tmp_path, monkeypatch):
    """Windows consoles default to cp1252; printing '→' or '≈' must not crash a run (CI regression)."""
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    assert cli.main(["run", "p8"]) == 0
    assert (tmp_path / "p8.json").is_file()
    assert sys.stdout.encoding.lower().replace("-", "") == "utf8"


def test_compare_missing_run_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    assert cli.main(["compare", "p8"]) == 2
    assert "run `rag-mcp-lab run p8` first" in capsys.readouterr().err


def test_list():
    assert cli.main(["list"]) == 0
