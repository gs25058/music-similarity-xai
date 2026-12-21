"""Knowledge retrieval for songpair_reasoning_v1 from the RAG cards in ``rag/cards``.

Order is fixed and must stay fixed if BM25 is ever replaced (for example by embeddings):

1. leakage filter first: ``retrievable`` drops cards linked to an evaluation pair (``strict`` also drops
   cards sharing one song) and any card about the pair being judged (``query_works``);
2. optional reviewed-only filter;
3. chunk filter: a chunk that names an excluded card (id or short name) is dropped too, because concept
   cards summarize case holdings by reference (e.g. a concept chunk citing the Skidmore card would carry
   the answer for the Taurus / Stairway to Heaven pair);
4. retrieval over the remaining chunks.

The query is built only from the frozen music fact catalog (which factors cross the unrelated-pair
baseline, commonness, repetition, missing measurements). Song titles, annotations and model output never
enter the query. Retrieved chunks are reference material for interpreting evidence; they do not add
music facts and cannot be cited as evidence ids.

Leakage registry: the cards declare links against ``rag/eval_registry`` (GitHub SMP release and
Yuan et al. 2023). Our evaluation uses the Hugging Face SMP release
(``data/external/smp_dataset/smp_dataset.csv``) whose titles are romanized, so it is merged in here as an
extra registry for filtering. Card validation keeps using ``rag/eval_registry`` unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import re
from functools import lru_cache
from pathlib import Path

from .rag_corpus import BM25, RAG_DIR, ROOT, chunks, load_cards, load_registries, retrievable

RAG_MODES = ("off", "strict", "pair", "none")
LOCAL_SMP = ROOT / "data/external/smp_dataset/smp_dataset.csv"
CHUNK_ID_RE = re.compile(r"\b(?:CASE|DOC|CONCEPT)-[A-Za-z0-9-]+(?:#\d+)?")

# Fixed Korean queries, one per evidence aspect, chosen from the frozen fact catalog.
QUERIES = dict(
    melody_support=("가락 구간 일치 유사 실질적 유사성 음정 순서", ["melody"]),
    melody_weak=("가락 일치 약함 유사성 낮음 가락 중심 판단", ["melody"]),
    common=("흔한 음형 음계 공유 재료 선행 작품 보호 범위", ["originality"]),
    uncommon=("드문 음정 독창성 창작성 보호", ["originality"]),
    rarity_unknown=("흔함 미확인 해석 제한 말뭉치", ["originality", "evidence_weighing"]),
    harmony=("화성 코드 진행 흔한 진행 약한 근거", ["harmony"]),
    accompaniment=("반주 베이스 리프 음형 편곡", ["bass_accompaniment"]),
    repeated=("반복 훅 짧은 구절 핵심 부분", ["structure"]),
    weighing=("근거 저울질 판단 상한 세는 규칙", ["evidence_weighing"]),
)


def local_smp_registry(path=LOCAL_SMP):
    """Our SMP release as ``{eval_id: (work_a, work_b)}`` (titles only, no labels)."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {f"smp_hf:{r['pair_number']}": (r["ori_title"], r["comp_title"]) for r in csv.DictReader(f)}


def merged_registry():
    return {**load_registries(), **local_smp_registry()}


def _sha256(paths):
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).encode() + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


@lru_cache(maxsize=1)
def corpus_state():
    registry = merged_registry()
    card_files = sorted((RAG_DIR / "cards").rglob("*.md"))
    registry_files = sorted((RAG_DIR / "eval_registry").glob("*.csv")) + ([LOCAL_SMP] if LOCAL_SMP.exists() else [])
    return dict(cards=load_cards(registry=registry), cards_sha256=_sha256(card_files),
                registry_sha256=_sha256(registry_files), card_count=len(card_files),
                registry_ids=len(registry))


def build_queries(facts):
    """Query names in priority order, from the fact catalog only (never titles, labels or model output)."""
    sup = {(f["factor"], f["predicate"]) for f in facts if f["role"] == "supports"}
    preds = {f["predicate"] for f in facts}
    names = ["melody_support" if any(fa == "melody" for fa, _ in sup) else "melody_weak"]
    names.append("common" if "common_intervals" in preds else "uncommon" if "uncommon_intervals" in preds else "rarity_unknown")
    if ("harmony", "pair_alignment_beyond_unrelated") in sup:
        names.append("harmony")
    if ("accompaniment_bass", "pair_alignment_beyond_unrelated") in sup:
        names.append("accompaniment")
    if ("salience", "repeated_in_song") in sup:
        names.append("repeated")
    names.append("weighing")
    return names


def retrieve(payload, facts, policy="strict", k=3, reviewed_only=False):
    """Return ``(knowledge, meta)``: prompt items and the run record for this payload."""
    if policy not in RAG_MODES[1:]:
        raise ValueError(policy)
    state = corpus_state()
    works = [payload["songs"]["a"]["title"], payload["songs"]["b"]["title"]]
    pool = retrievable(state["cards"], policy=policy, query_works=works)  # leakage filter before retrieval
    kept = {c["id"] for c in pool}  # leakage exclusions only, not the reviewed-only filter
    banned = {x for c in state["cards"] if c["id"] not in kept for x in (c["id"], c.get("short_name")) if x}
    if reviewed_only:
        pool = [c for c in pool if c["review"]["status"] == "human_reviewed"]
    items = [x for x in chunks(pool) if not any(b in x["text"] for b in banned)]  # still before retrieval
    names = build_queries(facts)
    index = BM25(items) if items else None
    hits, used_cards = [], set()
    for name in names:  # one chunk per aspect, from distinct cards, until k
        if index is None or len(hits) >= k:
            break
        query, factors = QUERIES[name]
        for h in index.search(query, k=len(index.items), factors=factors):
            if h["card_id"] not in used_cards:
                hits.append(dict(h, query_name=name))
                used_cards.add(h["card_id"])
                break
    knowledge = [dict(chunk_id=h["chunk_id"], kind=h["doc_type"], section=h["section"], review_status=h["review_status"],
                      authoring=h["authoring"], text=h["text"]) for h in hits]
    meta = dict(enabled=True, policy=policy, k=k, reviewed_only=reviewed_only, retriever="bm25_one_chunk_per_query",
                queries=[dict(name=n, query=QUERIES[n][0], factors=QUERIES[n][1]) for n in names],
                cards_sha256=state["cards_sha256"], registry_sha256=state["registry_sha256"],
                pool_cards=len(pool), excluded_cards=state["card_count"] - len(pool),
                pool_chunks=len(items), chunks_dropped_for_naming_excluded_cards=len(chunks(pool)) - len(items),
                retrieved=[dict(chunk_id=h["chunk_id"], score=h["score"], query_name=h["query_name"]) for h in hits],
                uses_unreviewed_knowledge=any(h["review_status"] != "human_reviewed" for h in hits))
    return knowledge, meta
