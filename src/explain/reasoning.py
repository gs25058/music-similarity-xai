"""Qwen reasoning over song-pair evidence: fact catalog, prompts, response schemas and automatic validation."""

import json
import re

V1, V2 = "songpair_reasoning_v1", "songpair_reasoning_v2"
VERDICTS = ("high_similarity", "review", "low_similarity", "insufficient_evidence")
ALPHA = 0.05
FACTOR_KO = {
    "melody": "가락",
    "harmony": "화성",
    "accompaniment_bass": "반주·베이스",
    "salience": "곡 안의 반복",
    "rarity": "음정 연쇄의 희소성",
    "reliability": "분석 신뢰도",
    "scope": "판단 범위",
}
SCOPES = ("local_passages", "multiple_passages", "undetermined")
CHUNK_ID_RE = re.compile(r"\b(?:CASE|DOC|CONCEPT)-[A-Za-z0-9-]+(?:#\d+)?")

MUSIC_FACTORS = ("melody", "harmony", "accompaniment_bass", "salience", "rarity")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9#.])\d+(?:\.\d+)?")
FREE_INTEGERS = 12  # small counts such as "3개 구간" need no source value
WORD_FIX = {"말뭉치": "비교 곡 모음"}

SYSTEM = """두 곡의 유사성 근거를 검토해 추가 검토가 필요한 정도를 판단하세요. 입력은 자동 분석의 측정값이며 정답이 아닙니다.
- pair: 두 곡 전체를 가락·화성·반주별로 정렬한 점수와, 무관한 곡 쌍 기준의 p값입니다. p가 작을수록 무관한 곡에서 드문 정렬입니다.
- passages: 가락 정렬 경로로 찾은 대응 구간입니다. 양쪽 시각, 추정 반음 이동, 기준을 넘은 창의 비율, 원곡 안 반복, 음정 연쇄 희소성이 있습니다.
- facts: 선택할 수 있는 주장입니다. evidence_ids, factor, role, predicate는 facts의 항목과 정확히 같아야 합니다.
가장 중요한 지지 근거와 반대·한계 근거를 고르고, reasoning에서 claim_id로 인용해 서로 비교하세요.
화성·반주가 무관한 곡 범위라는 사실은 가락 대응을 부정하지 않으며, 가락만 대응할 수 있음을 뜻합니다.
반복되는 구간과 드문 음정 연쇄는 그 대응이 곡의 핵심 부분일 가능성을 높이지만 표절의 증거는 아닙니다.
high_similarity는 가락과 다른 요소의 지지가 함께 있을 때만 쓰세요. 표절 여부는 판단하지 말고 G005 주장을 반드시 포함하세요.
explanation에는 어느 구간이 어떻게 대응하는지, 무엇이 반대 근거인지, 결론을 어디까지 말할 수 있는지를 자연스러운 한국어 문단으로 쓰세요."""

KNOWLEDGE_RULES = """
- knowledge: 판례·실무 지침·음악학 개념 카드에서 검색한 참고 자료입니다. 모두 사람 검수 전이며 이 두 곡에 대한 자료가 아닙니다.
knowledge는 근거를 해석하는 규칙과 법리의 참고로만 쓰세요. pair·passages의 측정값과 facts의 주장·역할을 바꾸거나 새 음악 근거로 쓰지 마세요.
참고한 자료는 reasoning.knowledge_ids에 chunk_id로 적으세요. 주장의 evidence_ids에는 knowledge를 넣을 수 없습니다. 입력에 없는 chunk_id는 쓰지 마세요."""

KNOWLEDGE_RULES_V2 = """
- knowledge: 판례·실무 지침·음악학 개념 카드에서 검색한 참고 자료입니다. 모두 사람 검수 전이며 이 두 곡에 대한 자료가 아닙니다.
knowledge는 근거를 해석하는 규칙과 법리의 참고로만 쓰세요. pair·passages의 측정값과 facts의 역할을 바꾸거나 새 음악 근거로 쓰지 마세요.
참고한 자료는 reasoning.knowledge_ids에 chunk_id로 적으세요. primary·counter의 fact_id에는 knowledge를 넣을 수 없습니다. 입력에 없는 chunk_id는 쓰지 마세요."""

SYSTEM_V2 = """두 곡의 유사성 근거를 검토해 추가 검토가 필요한 정도를 판단하세요. 입력은 자동 분석의 측정값이며 정답이 아닙니다.
- pair: 두 곡 전체를 가락·화성·반주별로 정렬한 점수와, 무관한 곡 쌍 기준의 p값입니다. p가 작을수록 무관한 곡에서 드문 정렬입니다.
- passages: 가락 정렬 경로로 찾은 대응 구간입니다. 양쪽 시각, 추정 반음 이동, 기준을 넘은 창의 비율, 원곡 안 반복, 음정 연쇄 희소성이 있습니다.
- facts: 고를 수 있는 사실입니다. role이 supports인 사실은 primary에서만, limits나 insufficient인 사실은 counter에서만 fact_id로 고를 수 있습니다. 고른 사실마다 statement를 한 문장으로 쓰세요.
등급은 다음 뜻으로만 쓰세요.
- high_similarity: primary에 가락 지지 사실이 있고, 화성·반주 정렬, 원곡 안 반복, 드문 음정 연쇄 중 하나 이상의 지지 사실도 함께 있을 때.
- review: primary에 가락 지지 사실이 있지만 high_similarity의 조건을 채우지 못할 때.
- low_similarity: 가락 지지 사실이 없고 곡 전체 정렬이 무관한 곡 쌍 범위일 때.
- insufficient_evidence: 가락 지지 사실이 없고, 다른 요소만 기준을 넘거나 측정이 불가능해 낮다고도 말할 수 없을 때.
G001~G005의 신뢰도·범위 한계는 모든 사례에 똑같이 붙는 조건입니다. 그것만으로 등급을 낮추지 말고 counter에서 결론의 범위를 밝히는 데 쓰세요.
화성·반주가 무관한 곡 범위라는 사실은 가락 대응을 부정하지 않으며, 가락만 대응할 수 있음을 뜻합니다.
표절 여부는 판단하지 마세요. 숫자를 쓸 때는 입력에 있는 값만 그대로 쓰세요.
explanation에는 어느 구간이 어떻게 대응하는지, 무엇이 반대 근거인지, 결론을 어디까지 말할 수 있는지를 자연스러운 한국어 문단으로 쓰세요."""


def knowledge_ids(payload):
    """Chunk ids of the retrieved knowledge; None when retrieval is off."""
    if "knowledge" not in payload:
        return None
    return [k["chunk_id"] for k in payload["knowledge"]]


def fact_catalog(payload):
    """Every claim the model may make, with a reference statement and its measurements."""
    facts = []

    def add(eid, factor, role, predicate, statement, data, priority=1):
        facts.append(
            dict(
                evidence_ids=[eid],
                factor=factor,
                role=role,
                predicate=predicate,
                statement=statement,
                data=data,
                review_priority=priority,
            )
        )

    pair = payload["pair"]
    for k, f in enumerate(("melody", "harmony", "accompaniment_bass"), 1):
        v = pair[f]
        name = FACTOR_KO[f]
        if v["p"] <= ALPHA:
            add(
                f"P00{k}",
                f,
                "supports",
                "pair_alignment_beyond_unrelated",
                f"두 곡 전체에서 {name} 정렬 점수가 무관한 곡 쌍 대부분보다 높습니다.",
                v,
                3,
            )
        else:
            add(
                f"P00{k}",
                f,
                "limits",
                "pair_alignment_within_unrelated",
                f"두 곡 전체의 {name} 정렬 점수는 무관한 곡 쌍에서도 흔히 나오는 범위입니다.",
                v,
                3 if f == "melody" else 2,
            )
    for e in payload["passages"]:
        eid = e["evidence_id"]
        if "run_net_p" in e:
            if e["run_net_p"] <= ALPHA:
                add(
                    eid,
                    "melody",
                    "supports",
                    "aligned_melody_passage",
                    "이 구간에서는 기준을 넘는 가락 창이 몰려 이어지며, 무관한 곡 쌍에서는 이만큼 길게 이어지는 경우가 드뭅니다.",
                    e,
                    3,
                )
            else:
                add(
                    eid,
                    "melody",
                    "limits",
                    "weak_passage_alignment",
                    "이 구간의 가락 대응은 무관한 곡 쌍에서도 흔히 나오는 길이입니다.",
                    e,
                    2,
                )
        elif e["windows_above_unrelated_q95"] >= 0.5:
            add(
                eid,
                "melody",
                "supports",
                "aligned_melody_passage",
                "이 구간에서는 가락 창이 시간 순서대로 이어지며 무관한 곡의 기준보다 비슷합니다.",
                e,
                3,
            )
        else:
            add(
                eid,
                "melody",
                "limits",
                "weak_passage_alignment",
                "이 구간은 정렬 경로에 들었지만 창 대부분이 무관한 곡의 기준을 넘지 못합니다.",
                e,
                2,
            )
        s = e["salience"]
        if s.get("repetitions", 0) >= 2:
            add(
                eid,
                "salience",
                "supports",
                "repeated_in_song",
                "이 구간은 원곡 안에서 여러 번 되풀이되는 부분입니다.",
                s,
                2,
            )
        else:
            add(
                eid,
                "salience",
                "limits",
                "not_repeated_in_song",
                "이 구간은 원곡 안에서 거의 되풀이되지 않는 부분입니다.",
                s,
                1,
            )
        r = e["rarity"]
        if r.get("status") != "available":
            add(
                eid,
                "rarity",
                "insufficient",
                "rarity_unavailable",
                "이 구간은 전사된 음이 적어 음정 연쇄의 희소성을 잴 수 없습니다.",
                r,
                1,
            )
        elif r["heldout_percentile"] >= 75:
            add(
                eid,
                "rarity",
                "supports",
                "uncommon_intervals",
                "이 구간의 음정 연쇄는 비교 말뭉치의 무관한 곡보다 드문 편입니다.",
                r,
                2,
            )
        else:
            add(
                eid,
                "rarity",
                "limits",
                "common_intervals",
                "이 구간의 음정 연쇄는 비교 말뭉치의 무관한 곡과 비교해 드물지 않습니다.",
                r,
                2,
            )
    rel = payload["reliability"]
    add(
        "G001",
        "reliability",
        "limits",
        "analyzer_validation",
        "분석기는 실제 재연주 사례에서 대략적인 구별만 검증됐고, 표절 사례는 리메이크보다 덜 정확합니다.",
        rel["validation"],
        3,
    )
    add(
        "G002",
        "reliability",
        "limits",
        "label_free_threshold",
        "기준은 무관한 곡 쌍의 분포로 정한 것이며 표절 여부를 가르는 법적 기준이 아닙니다.",
        rel["threshold"],
        2,
    )
    add(
        "G003",
        "rarity",
        "limits",
        "small_reference_corpus",
        "희소성 비교 말뭉치가 작아 흔함이나 독창성을 일반화할 수 없습니다.",
        rel["rarity_corpus"],
        2,
    )
    add(
        "G004",
        "reliability",
        "limits",
        "rhythm_not_measured",
        "리듬 비교는 신뢰도가 낮아 이번 근거에서 뺐으므로 리듬 차이나 일치는 판단할 수 없습니다.",
        rel["rhythm"],
        1,
    )
    add(
        "G005",
        "scope",
        "limits",
        "no_legal_judgment",
        "이 분석은 유사성의 근거를 정리할 뿐 표절 여부를 판정하지 않습니다.",
        dict(),
        3,
    )
    return facts


def response_schema(payload, max_claims=10):
    if payload.get("protocol") == V2:
        return response_schema_v2(payload)
    facts = fact_catalog(payload)
    ids = list(dict.fromkeys(i for f in facts for i in f["evidence_ids"]))
    factors = list(dict.fromkeys(f["factor"] for f in facts))
    predicates = list(dict.fromkeys(f["predicate"] for f in facts))
    cids = [f"C{i:03}" for i in range(1, max_claims + 1)]
    refs = dict(type="array", items=dict(type="string", enum=cids), maxItems=max_claims)
    schema = dict(
        type="object",
        properties=dict(
            claims=dict(
                type="array",
                minItems=1,
                maxItems=max_claims,
                items=dict(
                    type="object",
                    properties=dict(
                        claim_id=dict(type="string", enum=cids),
                        evidence_ids=dict(type="array", items=dict(type="string", enum=ids), minItems=1, maxItems=1),
                        factor=dict(type="string", enum=factors),
                        role=dict(type="string", enum=["supports", "limits", "insufficient"]),
                        predicate=dict(type="string", enum=predicates),
                        statement=dict(type="string", minLength=1, maxLength=240),
                    ),
                    required=["claim_id", "evidence_ids", "factor", "role", "predicate", "statement"],
                    additionalProperties=False,
                ),
            ),
            reasoning=dict(
                type="object",
                properties=dict(
                    primary_claim_ids=refs,
                    counter_claim_ids=refs,
                    limitation_claim_ids=refs,
                    conclusion_scope=dict(type="string", enum=list(SCOPES)),
                    weighing=dict(type="string", minLength=1, maxLength=650),
                ),
                required=[
                    "primary_claim_ids",
                    "counter_claim_ids",
                    "limitation_claim_ids",
                    "conclusion_scope",
                    "weighing",
                ],
                additionalProperties=False,
            ),
            verdict=dict(type="string", enum=list(VERDICTS)),
            explanation=dict(type="string", minLength=1, maxLength=1400),
        ),
        required=["claims", "reasoning", "verdict", "explanation"],
        additionalProperties=False,
    )
    kids = knowledge_ids(payload)
    if kids is not None:
        reasoning = schema["properties"]["reasoning"]
        reasoning["properties"]["knowledge_ids"] = dict(
            type="array", items=dict(type="string", enum=kids or ["unused"]), maxItems=len(kids)
        )
        reasoning["required"].append("knowledge_ids")
    return schema


def check_citations(reasoning, prose, payload, error):
    """Report citations of knowledge that was not in the input; returns the cited chunk ids (None without retrieval)."""
    kids = knowledge_ids(payload)
    cited = list(dict.fromkeys(map(str, list(reasoning.get("knowledge_ids", []) or []) + CHUNK_ID_RE.findall(prose))))
    if kids is None:
        if "knowledge_ids" in reasoning or cited:
            error("knowledge_citation_without_retrieval", sorted(cited))
        return None
    if not isinstance(reasoning.get("knowledge_ids"), list):
        error("knowledge_ids_missing")
    known = set(kids) | {k.split("#")[0] for k in kids}
    for k in cited:
        if k not in known:
            error("unknown_knowledge_citation", k)
    return [k for k in cited if k in kids]


def validate_response(value, payload):
    """Automatic contract checks of a response."""
    if payload.get("protocol") == V2:
        return validate_response_v2(value, payload)
    errors = []

    def error(code, detail=None):
        errors.append(dict(code=code, detail=detail))

    if not isinstance(value, dict) or set(value) != {"claims", "reasoning", "verdict", "explanation"}:
        return dict(valid=False, automatic_errors=[dict(code="response_fields")], claims=[], human_review_required=True)
    allowed = {(tuple(f["evidence_ids"]), f["factor"], f["role"], f["predicate"]): f for f in fact_catalog(payload)}
    seen = {}
    for c in value["claims"] if isinstance(value["claims"], list) else []:
        if not isinstance(c, dict) or set(c) != {
            "claim_id",
            "evidence_ids",
            "factor",
            "role",
            "predicate",
            "statement",
        }:
            error("claim_fields")
            continue
        cid = c["claim_id"]
        if not isinstance(cid, str) or not re.fullmatch(r"C\d{3}", cid) or cid in seen:
            error("claim_id", cid)
            continue
        seen[cid] = c
        key = (tuple(c["evidence_ids"]), c["factor"], c["role"], c["predicate"])
        if key not in allowed:
            error("unsupported_fact_binding", cid)
    r = value["reasoning"]
    if not isinstance(r, dict):
        error("reasoning_type")
        r = {}
    for field, roles in (
        ("primary_claim_ids", {"supports"}),
        ("counter_claim_ids", {"limits", "insufficient"}),
        ("limitation_claim_ids", {"limits", "insufficient"}),
    ):
        for cid in r.get(field, []):
            if cid not in seen:
                error("reasoning_unknown_claim", cid)
            elif seen[cid]["role"] not in roles:
                error("reasoning_role_mismatch", f"{field}:{cid}")
    supports = [c for c in seen.values() if c["role"] == "supports"]
    limits = [c for c in seen.values() if c["role"] != "supports"]
    support_factors = {
        c["factor"]
        for c in supports
        if c["factor"] in ("melody", "harmony", "accompaniment_bass", "salience", "rarity")
    }
    v = value["verdict"]
    if v == "high_similarity" and (len(support_factors) < 2 or not any(c["factor"] == "melody" for c in supports)):
        error("high_verdict_needs_melody_and_another_factor")
    if (
        v == "low_similarity"
        and any(
            c["predicate"] in ("pair_alignment_beyond_unrelated", "aligned_melody_passage") and c["factor"] == "melody"
            for c in supports
        )
        and not limits
    ):
        error("low_verdict_conflicts_with_melody_support")
    if v == "insufficient_evidence" and supports and not any(c["role"] in ("limits", "insufficient") for c in limits):
        error("insufficient_without_limits")
    if not any(c["evidence_ids"] == ["G005"] for c in seen.values()):
        error("scope_claim_missing", "G005")
    prose = " ".join(
        str(x) for x in [r.get("weighing", ""), value["explanation"]] + [c.get("statement", "") for c in seen.values()]
    )
    cited = check_citations(r, prose, payload, error)
    out = dict(
        valid=not errors,
        automatic_errors=errors,
        claims=list(seen),
        human_review_required=True,
        semantic_accuracy="not_measured_by_automatic_validation",
    )
    if cited is not None:
        out["knowledge_cited"] = cited
    return out


def messages(payload):
    if payload.get("protocol") == V2:
        system, rules, facts = SYSTEM_V2, KNOWLEDGE_RULES_V2, facts_v2(payload)
    else:
        system, rules = SYSTEM, KNOWLEDGE_RULES
        facts = [{k: v for k, v in f.items() if k != "review_priority"} for f in fact_catalog(payload)]
    content = dict(songs=payload["songs"], pair=payload["pair"], passages=payload["passages"], facts=facts)
    if knowledge_ids(payload) is not None:
        system += rules
        content["knowledge"] = [
            {k: x[k] for k in ("chunk_id", "kind", "section", "review_status", "text")} for x in payload["knowledge"]
        ]
    user = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": user}]},
    ]


def draft_response(payload):
    """Rule baseline."""
    if payload.get("protocol") == V2:
        return draft_response_v2(payload)
    facts = fact_catalog(payload)
    chosen = sorted(facts, key=lambda f: -f["review_priority"])[:9]
    if not any(f["evidence_ids"] == ["G005"] for f in chosen):
        chosen = chosen[:8] + [f for f in facts if f["evidence_ids"] == ["G005"]]
    claims = [
        dict(claim_id=f"C{i + 1:03}", **{k: f[k] for k in ("evidence_ids", "factor", "role", "predicate", "statement")})
        for i, f in enumerate(chosen)
    ]
    sup = [c["claim_id"] for c in claims if c["role"] == "supports"]
    lim = [c["claim_id"] for c in claims if c["role"] != "supports"]
    mel = any(c["factor"] == "melody" and c["role"] == "supports" for c in claims)
    other = {c["factor"] for c in claims if c["role"] == "supports"} - {"melody"}
    verdict = "high_similarity" if mel and other else "review" if mel else "low_similarity"
    return dict(
        claims=claims,
        reasoning=dict(
            primary_claim_ids=sup,
            counter_claim_ids=[],
            limitation_claim_ids=lim,
            conclusion_scope="local_passages" if mel else "undetermined",
            weighing="규칙 초안입니다.",
        ),
        verdict=verdict,
        explanation="규칙 초안입니다. 사람 검토가 필요합니다.",
    )


def facts_v2(payload):
    out = []
    for n, f in enumerate(fact_catalog(payload), 1):
        g = {k: v for k, v in f.items() if k != "review_priority"}
        for old, new in WORD_FIX.items():
            g["statement"] = g["statement"].replace(old, new)
        out.append(dict(fact_id=f"M{n:02}", **g))
    return out


def _role_ids(facts):
    sup = [f["fact_id"] for f in facts if f["role"] == "supports"]
    lim = [f["fact_id"] for f in facts if f["role"] != "supports" and f["evidence_ids"] != ["G005"]]
    return sup, lim


def response_schema_v2(payload):
    facts = facts_v2(payload)
    sup, lim = _role_ids(facts)

    def picks(ids, most):
        item = dict(
            type="object",
            properties=dict(
                fact_id=dict(type="string", enum=ids or ["unused"]),
                statement=dict(type="string", minLength=1, maxLength=240),
            ),
            required=["fact_id", "statement"],
            additionalProperties=False,
        )
        return dict(type="array", items=item, maxItems=min(most, len(ids)))

    reasoning = dict(
        type="object",
        properties=dict(
            conclusion_scope=dict(type="string", enum=list(SCOPES)),
            weighing=dict(type="string", minLength=1, maxLength=650),
        ),
        required=["conclusion_scope", "weighing"],
        additionalProperties=False,
    )
    kids = knowledge_ids(payload)
    if kids is not None:
        reasoning["properties"]["knowledge_ids"] = dict(
            type="array", items=dict(type="string", enum=kids or ["unused"]), maxItems=len(kids)
        )
        reasoning["required"].append("knowledge_ids")
    return dict(
        type="object",
        properties=dict(
            primary=picks(sup, 4),
            counter=picks(lim, 5),
            reasoning=reasoning,
            verdict=dict(type="string", enum=list(VERDICTS)),
            explanation=dict(type="string", minLength=1, maxLength=1400),
        ),
        required=["primary", "counter", "reasoning", "verdict", "explanation"],
        additionalProperties=False,
    )


def _input_numbers(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out += [float(x) for x in NUMBER_RE.findall(obj)]
    elif isinstance(obj, dict):
        for v in obj.values():
            _input_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _input_numbers(v, out)
    return out


def unsupported_numbers(text, payload):
    """Numbers in the text that match no input value, as written, rounded or as a percentage."""
    values = _input_numbers({k: v for k, v in payload.items() if k not in ("rag_meta", "evaluation_only")})
    bad = []
    for tok in NUMBER_RE.findall(text):
        x = float(tok)
        if "." not in tok and x <= FREE_INTEGERS:
            continue
        tol = 0.5 * 10 ** -(len(tok.split(".")[1]) if "." in tok else 0) + 1e-9
        if not any(abs(x - v) <= tol or (0 <= v <= 1 and abs(x - 100 * v) <= tol) for v in values):
            bad.append(tok)
    return bad


def validate_response_v2(value, payload):
    errors = []

    def error(code, detail=None):
        errors.append(dict(code=code, detail=detail))

    keys = {"primary", "counter", "reasoning", "verdict", "explanation"}
    if not isinstance(value, dict) or set(value) != keys:
        return dict(valid=False, automatic_errors=[dict(code="response_fields")], claims=[], human_review_required=True)
    facts = {f["fact_id"]: f for f in facts_v2(payload)}
    sup, lim = _role_ids(facts.values())
    seen = []
    for field, allowed in (("primary", set(sup)), ("counter", set(lim))):
        for x in value[field] if isinstance(value[field], list) else []:
            if not isinstance(x, dict) or set(x) != {"fact_id", "statement"}:
                error("pick_fields", field)
                continue
            if x["fact_id"] not in facts:
                error("unknown_fact", x["fact_id"])
            elif x["fact_id"] not in allowed:
                error("fact_role_mismatch", f"{field}:{x['fact_id']}")
            elif x["fact_id"] in seen:
                error("duplicate_fact", x["fact_id"])
            seen.append(x["fact_id"])
    r = value["reasoning"] if isinstance(value["reasoning"], dict) else {}
    primary = [facts[x["fact_id"]] for x in value["primary"] if isinstance(x, dict) and x.get("fact_id") in sup]
    melody = any(f["factor"] == "melody" for f in primary)
    other = {f["factor"] for f in primary if f["factor"] in MUSIC_FACTORS} - {"melody"}
    v = value["verdict"]
    if v == "high_similarity" and not (melody and other):
        error("high_verdict_needs_melody_and_another_factor")
    if v in ("low_similarity", "insufficient_evidence") and melody:
        error(f"{v}_conflicts_with_primary_melody_support")
    if v == "review" and not melody:
        error("review_needs_primary_melody_support")
    prose = " ".join(
        [str(r.get("weighing", "")), str(value["explanation"])]
        + [str(x.get("statement", "")) for f in ("primary", "counter") for x in value[f] if isinstance(x, dict)]
    )
    for tok in dict.fromkeys(unsupported_numbers(prose, payload)):
        error("number_not_in_input", tok)
    cited = check_citations(r, prose, payload, error)
    out = dict(
        valid=not errors,
        automatic_errors=errors,
        claims=seen,
        human_review_required=True,
        semantic_accuracy="not_measured_by_automatic_validation",
    )
    if cited is not None:
        out["knowledge_cited"] = cited
    return out


def expand_v2(value, payload):
    """A v2 response in the claims/reasoning shape of v1, with the scope fact G005 attached."""
    facts = {f["fact_id"]: f for f in facts_v2(payload)}
    claims, prim, counter, limits = [], [], [], []
    picks = [("p", x) for x in value.get("primary", [])] + [("c", x) for x in value.get("counter", [])]
    scope = next(f for f in facts.values() if f["evidence_ids"] == ["G005"])
    picks.append(("c", dict(fact_id=scope["fact_id"], statement=scope["statement"])))
    for kind, x in picks:
        f = facts.get(x.get("fact_id"))
        if f is None:
            continue
        cid = f"C{len(claims) + 1:03}"
        claims.append(
            dict(
                claim_id=cid,
                fact_id=f["fact_id"],
                statement=x["statement"],
                **{k: f[k] for k in ("evidence_ids", "factor", "role", "predicate")},
            )
        )
        (prim if kind == "p" else counter if f["factor"] in MUSIC_FACTORS else limits).append(cid)
    reasoning = dict(
        value.get("reasoning", {}), primary_claim_ids=prim, counter_claim_ids=counter, limitation_claim_ids=limits
    )
    return dict(claims=claims, reasoning=reasoning, verdict=value.get("verdict"), explanation=value.get("explanation"))


def draft_response_v2(payload):
    """Rule baseline for v2."""
    facts = facts_v2(payload)
    sup, lim = _role_ids(facts)
    by = {f["fact_id"]: f for f in facts}
    prim = sorted(sup, key=lambda i: -fact_catalog(payload)[int(i[1:]) - 1]["review_priority"])[:4]
    mel = any(by[i]["factor"] == "melody" for i in prim)
    other = {by[i]["factor"] for i in prim} - {"melody"}
    verdict = "high_similarity" if mel and other else "review" if mel else "low_similarity"
    return dict(
        primary=[dict(fact_id=i, statement=by[i]["statement"]) for i in prim],
        counter=[dict(fact_id=i, statement=by[i]["statement"]) for i in lim[:5]],
        reasoning=dict(conclusion_scope="local_passages" if mel else "undetermined", weighing="규칙 초안입니다."),
        verdict=verdict,
        explanation="규칙 초안입니다. 사람 검토가 필요합니다.",
    )
