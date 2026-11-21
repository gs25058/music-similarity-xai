import copy
from types import SimpleNamespace

import numpy as np
import pytest

from src.compare import compare_songs,public_song
from src.evidence import temporal_observations,digest
from src.song_scope import whole_song_evidence,union_intervals,reference_corpus
from src.song_reasoning import fact_catalog,draft_song_response,validate_song_response,reasoning_messages


def fixture():
    backend=SimpleNamespace(supported=["pitch_intervals","rhythm"],metadata=lambda:dict(backend="fixture"))
    songs={}
    for side in ("a","b"):
        sequence=temporal_observations(np.arange(12)*.5,
            pitch=np.arange(12)+60 if side=="a" else 72-np.arange(12),
            onset=np.arange(12)%2,source="model_prediction_not_verified")
        ws=[dict(index=i,start=float(start),end=float(start+10),actual_duration=10.,padded_duration=10.,
            embeddings={f:np.array([1.,0.]) for f in backend.supported},
            music_information=dict(status="model_prediction_not_verified",temporal=sequence))
            for i,start in enumerate((0,5,10))]
        songs[side]=dict(path=side+".wav",duration=20.,sample_rate=24000,windows=ws,
            structure=dict(status="unavailable",segments=[]))
    c=compare_songs(songs["a"],songs["b"],backend,top_k=4)
    return whole_song_evidence(c,songs,backend.metadata(),limit=4),songs,c,backend


def test_full_scan_precedes_topk_and_overlaps_never_inflate_coverage():
    p,s,c,b=fixture()
    assert c["full_song_scan"]["total_pairs"]==9
    for factor in c["full_song_scan"]["factors"].values():
        assert factor["valid_pairs"]==9 and factor["candidate_density"]==1
        assert factor["sides"]["a"]["candidate_extent"]["seconds"]==20
    assert union_intervals([dict(start=0,end=10),dict(start=5,end=15)],20)==[dict(start=0.,end=15.)]
    short=compare_songs(s["a"],s["b"],b,top_k=1)
    assert short["full_song_scan"]==c["full_song_scan"]
    assert any(f["predicate"]=="nonspecific_retrieval" for f in fact_catalog(p))


def test_whole_song_proposal_weighs_counterevidence_in_all_languages():
    p,*_=fixture()
    concepts=[]
    for language in ("ko_ko","en_ko","en_en"):
        q=copy.deepcopy(p);q["language_mode"]=language
        response=draft_song_response(q)
        result=validate_song_response(response,q)
        assert result["valid"],result
        assert response["reasoning"]["counter_claim_ids"]
        assert response["reasoning"]["limitation_claim_ids"]
        assert any(c["predicate"]=="temporal_counterevidence" for c in response["claims"])
        concepts.append([(c["evidence_ids"],c["factor"],c["predicate"]) for c in response["claims"]])
        assert reasoning_messages(q)[0]["content"][0]["text"]
    assert concepts[0]==concepts[1]==concepts[2]
    ko,en=fact_catalog(p,"ko"),fact_catalog(p,"en")
    assert [{k:v for k,v in f.items() if k!="statement"} for f in ko]==[{k:v for k,v in f.items() if k!="statement"} for f in en]


def test_omission_unknown_claim_and_unsupported_commonness_rejected():
    p,*_=fixture();response=draft_song_response(p)
    bad=copy.deepcopy(response);bad["reasoning"]["counter_claim_ids"]=[]
    assert "important_counterevidence_omitted" in {e["code"] for e in validate_song_response(bad,p)["automatic_errors"]}
    bad=copy.deepcopy(response);bad["reasoning"]["primary_claim_ids"]=["C999"]
    assert not validate_song_response(bad,p)["valid"]
    bad=copy.deepcopy(response);bad["explanation"]="두 곡에는 흔한 패턴입니다."
    assert not validate_song_response(bad,p)["valid"]


def test_historical_report_cannot_establish_full_scan_or_general_commonness():
    p,s,c,b=fixture();c.pop("full_song_scan")
    q=whole_song_evidence(c,s,b.metadata())
    assert q["whole_song"]["scan"]["status"]=="historical_candidates_only"
    assert q["whole_song"]["reference_commonness"]["status"]=="unavailable"
    r=draft_song_response(q);r["reasoning"]["conclusion_scope"]="distributed_candidates"
    assert not validate_song_response(r,q)["valid"]
    with pytest.raises(ValueError):
        reference_corpus([dict(original_id="test-song",split="test",song=s["a"])],b.metadata())
    ref=reference_corpus([dict(original_id="x",split="train",song=s["a"])],b.metadata())
    q=whole_song_evidence(c,s,b.metadata(),reference=ref,source_original_ids=["x"])
    assert all(v["eligible_originals"]==0 for v in q["whole_song"]["reference_commonness"]["observations"])


def test_reasoning_target_masking_and_legacy_encoding():
    from src.qwen_training import response_encoding
    class Tokenizer:
        def __call__(self,text,**kwargs):
            return dict(input_ids=list(range(len(text))),offset_mapping=[(i,i+1) for i in range(len(text))])
    p,*_=fixture();target=draft_song_response(p)
    text,ids,roles,mask=response_encoding(Tokenizer(),target,dict(claims=True,reasoning=True,verdict=False,explanation=True))
    assert "reasoning" in roles and "citation" in roles
    assert all(not m for role,m in zip(roles,mask) if role=="verdict")
    assert any(m for role,m in zip(roles,mask) if role=="reasoning")


def test_prompt_display_sampling_does_not_mutate_full_evidence():
    p,*_=fixture()
    for e in p["evidence"]:
        e["temporal_comparison"]["pitch_intervals"]["direction_pairs"]=[[1,-1]]*24
    before=digest(p)
    first=reasoning_messages(p);second=reasoning_messages(p)
    assert digest(p)==before and first==second
    assert "direction_pairs_display_sample" in first[1]["content"][0]["text"]


def test_local_support_allows_explicitly_qualified_whole_song_abstention():
    p,*_=fixture();response=draft_song_response(p)
    assert response["reasoning"]["primary_claim_ids"]
    response["verdict"]="insufficient_evidence"
    check=validate_song_response(response,p)
    assert check["valid"],check


def test_abstention_with_support_requires_a_cited_reason_for_insufficiency():
    p,*_=fixture();response=draft_song_response(p)
    response["verdict"]="insufficient_evidence"
    response["reasoning"]["limitation_claim_ids"]=[
        c["claim_id"] for c in response["claims"] if c["predicate"] in ("analysis_scope","retrieved_extent")]
    check=validate_song_response(response,p)
    assert "unqualified_abstention_with_support" in {e["code"] for e in check["automatic_errors"]}
