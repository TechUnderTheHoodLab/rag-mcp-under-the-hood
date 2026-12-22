from rag_mcp_lab.chunking import (
    chunk_sections,
    fixed,
    parent_child,
    recursive,
    sentences,
    split_text,
    structure,
    toy_fixed,
    toy_structure,
)
from rag_mcp_lab.corpus.support_center import DOCS

PAGE = {
    "file": "a.html",
    "title": "Page",
    "sections": [("Page", ["Intro paragraph."]), ("Part", ["One. Two. Three.", "x" * 500])],
}


def test_split_text_respects_size_and_keeps_text():
    text = "First paragraph here.\nSecond one. It has two sentences.\n" + "word " * 100
    parts = split_text(text, 80)
    assert all(len(p) <= 80 for p in parts)
    assert "".join(parts).replace(" ", "").replace("\n", "").replace(".", "") == text.replace(" ", "").replace(
        "\n", ""
    ).replace(".", "")


def test_split_text_short_text_is_one_piece():
    assert split_text("short", 100) == ["short"]


def test_structure_adds_heading_path_and_never_crosses_sections():
    chunks = structure([PAGE], 300, prefix=True)
    assert chunks[0]["text"].startswith("Page\n")
    assert all(c["text"].startswith(("Page\n", "Page > Part\n")) for c in chunks)
    assert {c["section"] for c in chunks} == {"Page", "Part"}
    assert all("Intro" not in c["text"] for c in chunks if c["section"] == "Part")


def test_structure_without_prefix():
    assert structure([PAGE], 300, prefix=False)[0]["text"] == "Intro paragraph."


def test_fixed_overlap():
    a = fixed([PAGE], 100, overlap=20)
    assert a[0]["text"][-20:] == a[1]["text"][:20]


def test_recursive_and_sections_cover_page():
    assert recursive([PAGE], 200)
    assert all(c["text"].startswith(("Page", "Page > Part")) for c in chunk_sections([PAGE], 200))


def test_parent_child_keeps_parent_text():
    chunks = parent_child([PAGE], 150, 2000)
    assert all(c["text"].split("\n", 1)[1] in c["parent"] for c in chunks)


def test_sentences():
    assert sentences("One. Two! (Three) four.\nNext") == ["One.", "Two!", "(Three) four.", "Next"]


def test_toy_chunkers():
    s = toy_structure()
    assert len(s) == sum(text.count("\n## ") for _, text in DOCS.values())
    assert all(" > " in c["text"].split("\n", 1)[0] for c in s)
    assert all(len(c["text"]) <= 160 for c in toy_fixed())
