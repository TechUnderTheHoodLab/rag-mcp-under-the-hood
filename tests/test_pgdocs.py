from rag_mcp_lab.corpus.pgdocs import head_text, load_pages, page_text


def test_head_text_drops_anchor():
    assert head_text("  Limits   # ") == "Limits"


def test_paragraph_mode_joins_lines_and_separates_cells(html_dir):
    (pg,) = load_pages(paragraphs=True, html_dir=html_dir)
    assert pg["title"] == "Limits"
    heads = [h for h, _ in pg["sections"]]
    assert heads == ["Limits", "Notes"]
    first = pg["sections"][0][1]
    assert "Some limits of PostgreSQL." in first
    assert any("relation size | 32 TB" in p for p in first)


def test_paragraph_mode_keeps_code_and_note_titles(html_dir):
    (pg,) = load_pages(paragraphs=True, html_dir=html_dir)
    notes = pg["sections"][1][1]
    assert any(p.startswith("Note:") for p in notes)
    assert "SELECT 1; ⏎ SELECT 2;" in notes


def test_navigation_is_removed(html_dir):
    (pg,) = load_pages(paragraphs=False, html_dir=html_dir)
    text = page_text(pg)
    assert "nav" not in text.split("\n")
    assert "footer" not in text
