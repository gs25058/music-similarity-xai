"""RAG knowledge cards for the judgment model: loading, validation, leakage filtering, retrieval.

Cards live in ``rag/cards/<kind>/<ID>.md`` as YAML front matter plus a Korean Markdown body.
Two kinds of provenance are kept apart on purpose:

* ``case_law`` / ``doctrine`` cards are structured from public primary sources. Every
  factual sentence in the body cites a stored quote ``[Q1]`` whose source URL and locator
  are in the front matter. Claude only summarizes; a human must check each quote.
* ``concept`` cards are written by Claude from general music-theory knowledge and are
  flagged ``claude_generated`` until a human reviews them.

Leakage: evaluation sets (SMP pairs, Yuan et al. 2023 40 cases) are listed in
``rag/eval_registry``. A card whose disputed works match an evaluation pair carries the
answer for that pair, so it is excluded from retrieval while those sets are evaluated.
The match is recomputed from titles on every load, so a declared link cannot drift.
"""
from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = ROOT / "rag"
DOC_TYPES = ("case_law", "doctrine", "concept")
AUTHORING = ("claude_structured_from_source", "claude_generated", "human_written")
REVIEW_STATUS = ("needs_human_review", "human_reviewed", "rejected")
QUOTE_VERIFICATION = ("tool_extracted_unverified", "secondary_source_unverified", "human_verified")
SOURCE_KINDS = ("primary_opinion", "official_guidance", "case_database", "secondary_commentary", "dataset")
FACTORS = ("melody", "rhythm", "harmony", "bass_accompaniment", "structure", "lyrics", "sound_recording",
           "access", "independent_creation", "originality", "selection_arrangement", "lay_listener",
           "expert_analysis", "procedure", "evidence_weighing")
POLICIES = ("strict", "pair", "none")
MIN_SUBSTRING = 4  # shorter normalized titles ("joy", "와") only match exactly


def normalize_title(text):
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[^0-9a-z\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]+", "", text)


def title_matches(card_title, registry_title):
    a, b = normalize_title(card_title), normalize_title(registry_title)
    if not a or not b:
        return False
    return a == b or (len(a) >= MIN_SUBSTRING and a in b)


def load_registries(directory=None):
    """Evaluation pairs as ``{eval_id: (work_a, work_b)}``; never includes labels."""
    directory = Path(directory or RAG_DIR / "eval_registry")
    pairs = {}
    for path in sorted(directory.glob("*.csv")):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pairs[row["eval_id"]] = (row["work_a"], row["work_b"])
    return pairs


def compute_leakage(works, registry):
    """Pair links need both disputed works in one evaluation pair; song links need one."""
    titles = [w.get("title") for w in works or [] if w.get("title")]
    pair_links, song_links = [], []
    for eval_id, (a, b) in registry.items():
        hit_a = {i for i, t in enumerate(titles) if title_matches(t, a)}
        hit_b = {i for i, t in enumerate(titles) if title_matches(t, b)}
        # Two different card works cover both sides, or both sides share one title
        # (a same-title dispute such as two songs called "Love Is a Wonderful Thing").
        distinct = any(i != j for i in hit_a for j in hit_b)
        same_title = hit_a and hit_b and len(titles) >= 1 and normalize_title(a) == normalize_title(b)
        if distinct or same_title or (hit_a and hit_b and len(titles) == 1):
            pair_links.append(eval_id)
        elif hit_a or hit_b:
            song_links.append(eval_id)
    return sorted(pair_links), sorted(song_links)


def parse_card(path):
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: missing YAML front matter")
    _, front, body = text.split("---\n", 2)
    meta = yaml.safe_load(front) or {}
    meta["body"] = body.strip()
    meta["path"] = str(Path(path).relative_to(ROOT)) if Path(path).is_relative_to(ROOT) else str(path)
    return meta


def load_cards(directory=None, registry=None):
    directory = Path(directory or RAG_DIR / "cards")
    registry = load_registries() if registry is None else registry
    cards = []
    for path in sorted(directory.rglob("*.md")):
        card = parse_card(path)
        pair, song = compute_leakage(card.get("works"), registry)
        card["computed_leakage"] = dict(pair_links=pair, song_links=song)
        cards.append(card)
    return cards


def sections(body):
    """Split a card body on ``## `` headings; text before the first heading is dropped."""
    out, title, lines = [], None, []
    for line in body.splitlines():
        if line.startswith("## "):
            if title is not None:
                out.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif title is not None:
            lines.append(line)
    if title is not None:
        out.append((title, "\n".join(lines).strip()))
    return out


def validate_cards(cards, registry=None):
    """Return ``(errors, warnings)`` as lists of strings. Errors block the build."""
    registry = load_registries() if registry is None else registry
    # Long titles only: short ones ("Roar", "소녀") collide with ordinary prose.
    eval_titles = {normalize_title(t): eid for eid, pair in registry.items() for t in pair
                   if len(normalize_title(t)) >= 8}
    errors, warnings = [], []
    ids = Counter(c.get("id") for c in cards)
    by_id = {c.get("id"): c for c in cards}
    holdout_names = {c["id"]: c.get("short_name") for c in cards
                     if c.get("doc_type") == "case_law" and c["computed_leakage"]["pair_links"]}
    for c in cards:
        cid, where = c.get("id"), c.get("path")
        err = lambda msg: errors.append(f"{where}: {msg}")
        warn = lambda msg: warnings.append(f"{where}: {msg}")
        if not cid or ids[cid] > 1:
            err(f"id missing or duplicated: {cid}")
        if cid and Path(where).stem != cid:
            err("file name must equal id")
        kind = c.get("doc_type")
        if kind not in DOC_TYPES:
            err(f"doc_type must be one of {DOC_TYPES}")
        for key in ("title", "summary_ko", "factors", "provenance", "review", "leakage"):
            if not c.get(key):
                err(f"missing {key}")
        bad = set(c.get("factors") or []) - set(FACTORS)
        if bad:
            err(f"unknown factors {sorted(bad)}")
        prov, review = c.get("provenance") or {}, c.get("review") or {}
        if prov.get("authoring") not in AUTHORING:
            err(f"provenance.authoring must be one of {AUTHORING}")
        if review.get("status") not in REVIEW_STATUS:
            err(f"review.status must be one of {REVIEW_STATUS}")
        if review.get("status") == "human_reviewed" and not review.get("reviewer"):
            err("human_reviewed needs review.reviewer")
        sources = {s.get("id"): s for s in c.get("sources") or []}
        quotes = {q.get("id"): q for q in c.get("quotes") or []}
        for s in sources.values():
            if s.get("kind") not in SOURCE_KINDS or not str(s.get("url", "")).startswith("https://"):
                err(f"source {s.get('id')} needs kind in {SOURCE_KINDS} and an https url")
        for q in quotes.values():
            if q.get("source") not in sources:
                err(f"quote {q.get('id')} cites unknown source {q.get('source')}")
            if not q.get("locator") or not q.get("text"):
                err(f"quote {q.get('id')} needs locator and text")
            if q.get("verification") not in QUOTE_VERIFICATION:
                err(f"quote {q.get('id')} verification must be one of {QUOTE_VERIFICATION}")
            elif q["verification"] != "human_verified" and review.get("status") == "human_reviewed":
                err(f"human_reviewed card has unverified quote {q.get('id')}")
        cited = set(re.findall(r"\[(Q\d+)\]", c.get("body", "")))
        for q in sorted(cited - set(quotes)):
            err(f"body cites missing quote {q}")
        for q in sorted(set(quotes) - cited):
            warn(f"quote {q} is never cited in the body")
        if kind in ("case_law", "doctrine"):
            if not sources or not quotes:
                err(f"{kind} cards need sources and quotes")
            if prov.get("authoring") == "claude_generated":
                err(f"{kind} cards must be structured from sources, not generated")
        if kind == "case_law":
            for key in ("short_name", "citation", "jurisdiction", "decision_date", "works", "outcome"):
                if not c.get(key):
                    err(f"case_law needs {key}")
            if any(not w.get("title") for w in c.get("works") or []):
                warn("a work without title cannot be checked against evaluation registries")
        if kind == "concept":
            if prov.get("authoring") != "claude_generated" and review.get("status") != "human_reviewed":
                warn("concept card is neither marked generated nor human reviewed")
            if c.get("works"):
                err("concept cards must not name disputed works; put them in a case_law card")
            body = c.get("body", "")
            for hid, name in holdout_names.items():
                if name and name.lower() in body.lower():
                    err(f"concept body names held-out case {name} ({hid})")
            flat = normalize_title(body)
            for title, eid in eval_titles.items():
                if title in flat:
                    err(f"concept body mentions a work from evaluation pair {eid}")
        declared = c.get("leakage") or {}
        computed = c["computed_leakage"]
        if sorted(declared.get("pair_links") or []) != computed["pair_links"]:
            err(f"leakage.pair_links {declared.get('pair_links')} != computed {computed['pair_links']}")
        if sorted(declared.get("song_links") or []) != computed["song_links"]:
            err(f"leakage.song_links {declared.get('song_links')} != computed {computed['song_links']}")
        for rid in c.get("related_cards") or []:
            if rid not in by_id:
                err(f"related card {rid} does not exist")
            elif kind == "concept" and by_id[rid]["computed_leakage"]["pair_links"]:
                err(f"concept card links held-out case card {rid}")
            elif kind == "concept" and by_id[rid]["computed_leakage"]["song_links"]:
                warn(f"concept card links {rid}, which strict retrieval drops")
        if '"' in re.sub(r"`[^`]*`", "", c.get("body", "")):
            warn("straight double quote in Korean prose; use curly quotes")
        if not sections(c.get("body", "")):
            err("body needs at least one '## ' section")
    return errors, warnings


def retrievable(cards, policy="strict", eval_ids=None, query_works=None):
    """Cards allowed in retrieval.

    ``policy``: ``strict`` drops cards sharing even one work with an evaluation pair,
    ``pair`` drops only cards about the same pair, ``none`` keeps all (deployment).
    ``eval_ids``: restrict the check to these evaluation ids (default: every registry id).
    ``query_works``: titles of the pair being judged; a card about the same pair is
    always dropped so the retriever never hands the model the answer for its own input.
    """
    if policy not in POLICIES:
        raise ValueError(policy)
    keep = []
    for c in cards:
        leak = c["computed_leakage"]
        links = leak["pair_links"] + (leak["song_links"] if policy == "strict" else [])
        if eval_ids is not None:
            links = [x for x in links if x in set(eval_ids)]
        if policy != "none" and links:
            continue
        if query_works and len(query_works) == 2:
            pair, _ = compute_leakage(c.get("works"), {"query": tuple(query_works)})
            if pair:
                continue
        keep.append(c)
    return keep


def chunks(cards):
    """One retrievable chunk per card section, carrying the citation id ``<card>#<n>``."""
    out = []
    for c in cards:
        head = f"{c['title']}\n{c.get('summary_ko', '')}"
        quotes = {q["id"]: q for q in c.get("quotes") or []}
        sources = {s["id"]: s for s in c.get("sources") or []}
        for n, (title, text) in enumerate(sections(c["body"]), 1):
            cited = [quotes[q] for q in dict.fromkeys(re.findall(r"\[(Q\d+)\]", text)) if q in quotes]
            # Verbatim source text travels with the Korean summary so the model can quote it
            # and English queries still match.
            original = "".join(f"\n> [{q['id']}] {q['text']} ({q['locator']})" for q in cited)
            out.append(dict(chunk_id=f"{c['id']}#{n}", card_id=c["id"], doc_type=c["doc_type"], section=title,
                            text=f"{head}\n## {title}\n{text}{original}", factors=c.get("factors", []),
                            review_status=c["review"]["status"], authoring=c["provenance"]["authoring"],
                            quotes=cited, sources={q["source"]: sources[q["source"]] for q in cited}))
    return out


def _tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    words = re.findall(r"[a-z0-9]+|[\uac00-\ud7a3]+", text)
    out = []
    for w in words:
        if re.match(r"[\uac00-\ud7a3]", w):
            out += [w[i:i + 2] for i in range(max(1, len(w) - 1))]  # Korean: character bigrams
        else:
            out.append(w)
    return out


class BM25:
    """Dependency-free BM25 over card sections; good enough for a few hundred chunks."""

    def __init__(self, items, k1=1.5, b=.75):
        self.items, self.k1, self.b = items, k1, b
        self.docs = [Counter(_tokens(x["text"])) for x in items]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}

    def search(self, query, k=5, factors=None):
        q = _tokens(query)
        scored = []
        for item, doc, length in zip(self.items, self.docs, self.lengths):
            if factors and not set(factors) & set(item["factors"]):
                continue
            s = sum(self.idf.get(t, 0) * doc[t] * (self.k1 + 1) /
                    (doc[t] + self.k1 * (1 - self.b + self.b * length / self.avg)) for t in q if t in doc)
            if s > 0:
                scored.append((s, item))
        scored.sort(key=lambda x: -x[0])
        return [dict(score=round(s, 4), **item) for s, item in scored[:k]]


def export_jsonl(cards, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in chunks(cards):
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")  # YAML dates
    return path
