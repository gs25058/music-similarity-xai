"""Validate, export and search the knowledge cards in rag/cards."""

import argparse
import json
import sys
from collections import Counter

from src.explain.rag_corpus import BM25, POLICIES, chunks, export_jsonl, load_cards, retrievable, validate_cards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("status")
    for name in ("build", "search"):
        q = sub.add_parser(name)
        q.add_argument(
            "--policy",
            choices=POLICIES,
            default="strict",
            help="strict: drop cards sharing any work with an evaluation pair (default)",
        )
        q.add_argument("--eval-ids", nargs="*", help="only guard these evaluation ids (default: all)")
        q.add_argument("--allow-unreviewed", action="store_true", default=True)
        q.add_argument(
            "--reviewed-only",
            dest="allow_unreviewed",
            action="store_false",
            help="keep only cards with review.status=human_reviewed",
        )
    sub.choices["build"].add_argument("--out", default="results/rag/cards.jsonl")
    s = sub.choices["search"]
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--work-a")
    s.add_argument("--work-b")
    args = p.parse_args()

    cards = load_cards()
    errors, warnings = validate_cards(cards)
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    if errors:
        for e in errors:
            print("error:", e, file=sys.stderr)
        sys.exit(1)
    if args.command == "validate":
        print(json.dumps(dict(cards=len(cards), errors=0, warnings=len(warnings)), ensure_ascii=False))
        return
    if args.command == "status":
        print(
            json.dumps(
                dict(
                    by_type=Counter(c["doc_type"] for c in cards),
                    by_review=Counter(c["review"]["status"] for c in cards),
                    unverified_quotes=sum(
                        q["verification"] != "human_verified" for c in cards for q in c.get("quotes") or []
                    ),
                    held_out_pair=[c["id"] for c in cards if c["computed_leakage"]["pair_links"]],
                    held_out_song_only=[
                        c["id"]
                        for c in cards
                        if c["computed_leakage"]["song_links"] and not c["computed_leakage"]["pair_links"]
                    ],
                    retrievable={pol: len(retrievable(cards, pol)) for pol in POLICIES},
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    works = [args.work_a, args.work_b] if getattr(args, "work_a", None) and args.work_b else None
    pool = retrievable(cards, args.policy, args.eval_ids, query_works=works)
    if not args.allow_unreviewed:
        pool = [c for c in pool if c["review"]["status"] == "human_reviewed"]
    if args.command == "build":
        path = export_jsonl(pool, args.out)
        print(
            json.dumps(
                dict(out=str(path), cards=len(pool), chunks=len(chunks(pool)), policy=args.policy), ensure_ascii=False
            )
        )
    else:
        for hit in BM25(chunks(pool)).search(args.query, k=args.k):
            print(
                f"{hit['score']:8.3f}  {hit['chunk_id']}  [{hit['authoring']}, {hit['review_status']}]  {hit['section']}"
            )


if __name__ == "__main__":
    main()
