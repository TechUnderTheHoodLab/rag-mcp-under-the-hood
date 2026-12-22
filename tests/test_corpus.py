from rag_mcp_lab.corpus.gold import EXACT, GOLD, P1_QUESTIONS, SUBSET, VI, subset_pages
from rag_mcp_lab.corpus.support_center import DOCS, QUESTIONS


def test_gold_shape():
    assert len(GOLD) == len(VI) == 30
    assert all(f.endswith(".html") and e for _, f, e in GOLD)
    assert max(EXACT) < len(GOLD)
    assert len(P1_QUESTIONS) == 5


def test_subset_is_deterministic_and_keeps_answer_pages():
    pages = [{"file": f, "title": f, "sections": [(f, ["x"])]} for f in {f for _, f, _ in GOLD}]
    pages += [{"file": f"other-{i:04d}.html", "title": "o", "sections": [("o", ["x"])]} for i in range(400)]
    pages += [{"file": "runtime-config-zzz.html", "title": "r", "sections": [("r", ["x"])]}]
    a, b = subset_pages(pages), subset_pages(list(reversed(pages)))
    assert [p["file"] for p in a] == [p["file"] for p in b]
    assert len(a) == SUBSET
    files = {p["file"] for p in a}
    assert {f for _, f, _ in GOLD} <= files
    assert "runtime-config-zzz.html" in files


def test_toy_corpus_facts_exist():
    text = " ".join(t for _, t in DOCS.values())
    for _, fact, kind in QUESTIONS:
        facts = fact if isinstance(fact, tuple) else (fact,)
        assert any(f in text for f in facts)
        assert kind in {"exact", "paraphrase", "mixed"}
    assert {a for a, _ in DOCS.values()} == {"public", "internal"}
