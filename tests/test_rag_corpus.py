import textwrap

from src.explain.rag_corpus import (
    BM25,
    chunks,
    compute_leakage,
    load_cards,
    normalize_title,
    retrievable,
    title_matches,
    validate_cards,
)

REGISTRY = {"smp:1": ("Artist - Song One (Official Video)", "Other - Song Two"), "yuan:1": ("Same Title", "Same Title")}


def card(tmp_path, cid, kind="case_law", works=None, body="## 개요\n내용 [Q1]", leakage=None, **extra):
    front = dict(
        id=cid,
        doc_type=kind,
        title=cid,
        short_name=cid,
        citation="c",
        jurisdiction="j",
        decision_date="2020",
        works=works or [],
        outcome=dict(label="x"),
        summary_ko="요약",
        factors=["melody"],
        provenance=dict(authoring="claude_structured_from_source"),
        review=dict(status="needs_human_review"),
        leakage=leakage or dict(pair_links=[], song_links=[]),
        sources=[dict(id="S1", kind="primary_opinion", url="https://example.org", title="t")],
        quotes=[dict(id="Q1", source="S1", locator="p.1", text="quote", verification="tool_extracted_unverified")],
    )
    front.update(extra)
    import yaml

    path = tmp_path / f"{cid}.md"
    path.write_text(
        "---\n" + yaml.safe_dump(front, allow_unicode=True) + "---\n" + textwrap.dedent(body), encoding="utf-8"
    )
    return path


def test_title_matching_is_normalized_and_guards_short_titles():
    assert normalize_title("Love Is A Wonderful Thing (1991)") == "loveisawonderfulthing1991"
    assert title_matches("Song One", "Artist - Song One (Official Video)")
    assert not title_matches("Joy", "Joyful Noise")  # short titles must match exactly
    assert title_matches("Joy", "joy")


def test_pair_and_song_leakage():
    both = [dict(title="Song One"), dict(title="Song Two")]
    assert compute_leakage(both, REGISTRY) == (["smp:1"], [])
    assert compute_leakage([dict(title="Song One"), dict(title="Unrelated")], REGISTRY) == ([], ["smp:1"])
    assert compute_leakage([dict(title="Same Title"), dict(title="Same Title")], REGISTRY) == (["yuan:1"], [])


def test_validator_rejects_undeclared_leakage_and_missing_quotes(tmp_path):
    card(tmp_path, "CASE-A", works=[dict(title="Song One"), dict(title="Song Two")])
    card(tmp_path, "CASE-B", body="## 개요\n없는 인용 [Q9]")
    cards = load_cards(tmp_path, REGISTRY)
    errors, _ = validate_cards(cards, REGISTRY)
    assert any("CASE-A" in e and "pair_links" in e for e in errors)
    assert any("CASE-B" in e and "Q9" in e for e in errors)


def test_concept_cards_cannot_name_held_out_cases(tmp_path):
    card(
        tmp_path,
        "CASE-A",
        works=[dict(title="Song One"), dict(title="Song Two")],
        leakage=dict(pair_links=["smp:1"], song_links=[]),
    )
    card(
        tmp_path,
        "CONCEPT-X",
        kind="concept",
        body="## 정의\nCASE-A 사건에서 보듯",
        sources=[],
        quotes=[],
        provenance=dict(authoring="claude_generated"),
        related_cards=["CASE-A"],
    )
    errors, _ = validate_cards(load_cards(tmp_path, REGISTRY), REGISTRY)
    assert any("held-out case" in e for e in errors)
    assert any("links held-out case card" in e for e in errors)


def test_retrieval_policies_and_query_pair(tmp_path):
    card(
        tmp_path,
        "CASE-A",
        works=[dict(title="Song One"), dict(title="Song Two")],
        leakage=dict(pair_links=["smp:1"], song_links=[]),
    )
    card(
        tmp_path,
        "CASE-B",
        works=[dict(title="Song One"), dict(title="Unrelated")],
        leakage=dict(pair_links=[], song_links=["smp:1"]),
    )
    card(tmp_path, "CASE-C", works=[dict(title="Alpha Song"), dict(title="Beta Song")])
    cards = load_cards(tmp_path, REGISTRY)
    assert validate_cards(cards, REGISTRY)[0] == []

    def ids(xs):
        return sorted(c["id"] for c in xs)

    assert ids(retrievable(cards, "strict")) == ["CASE-C"]
    assert ids(retrievable(cards, "pair")) == ["CASE-B", "CASE-C"]
    assert ids(retrievable(cards, "none")) == ["CASE-A", "CASE-B", "CASE-C"]
    assert ids(retrievable(cards, "strict", eval_ids=["yuan:1"])) == ["CASE-A", "CASE-B", "CASE-C"]
    # Deployment: the card about the very pair being judged is never retrieved.
    assert ids(retrievable(cards, "none", query_works=["Alpha Song", "Beta Song"])) == ["CASE-A", "CASE-B"]


def test_chunks_carry_cited_quotes_and_bm25_finds_them(tmp_path):
    card(
        tmp_path,
        "CASE-C",
        works=[dict(title="Alpha Song")],
        body="## 판단\n하행 반음계는 공유 재료 [Q1]\n## 주의\n기타",
    )
    cards = load_cards(tmp_path, REGISTRY)
    items = chunks(cards)
    assert [x["chunk_id"] for x in items] == ["CASE-C#1", "CASE-C#2"]
    assert items[0]["quotes"][0]["id"] == "Q1" and "> [Q1] quote" in items[0]["text"]
    assert items[1]["quotes"] == []
    assert BM25(items).search("반음계", k=1)[0]["chunk_id"] == "CASE-C#1"
    assert BM25(items).search("quote", k=1)[0]["chunk_id"] == "CASE-C#1"


def test_repository_cards_are_valid_and_eval_cases_are_held_out():
    cards = load_cards()
    errors, _ = validate_cards(cards)
    assert errors == []
    assert all(c["review"]["status"] == "needs_human_review" for c in cards)
    strict = {c["id"] for c in retrievable(cards, "strict")}
    for c in cards:
        if c["computed_leakage"]["pair_links"] or c["computed_leakage"]["song_links"]:
            assert c["id"] not in strict
        if c["doc_type"] == "concept":
            assert c["provenance"]["authoring"] == "claude_generated" and not c.get("quotes")
    assert all(not c["path"].startswith("/") for c in cards)  # paths are repo-relative


def test_export_handles_yaml_dates(tmp_path):
    import json

    from src.explain.rag_corpus import export_jsonl

    cards = load_cards()
    path = export_jsonl(retrievable(cards, "strict"), tmp_path / "cards.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows and all(r["chunk_id"].split("#")[0] in {c["id"] for c in cards} for r in rows)
