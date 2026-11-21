"""Full-song scan statistics and diverse evidence, independent of LLM prose.

Window coverage is observable retrieval extent, never a probability or a
statement that the songs have been proved similar/different.
"""
import copy
import math
from collections import defaultdict

import numpy as np

from .evidence import compact_evidence, digest


def union_intervals(intervals, duration):
    result=[]
    for item in sorted(intervals,key=lambda x:x["start"]):
        start=max(0.,min(float(duration),float(item["start"])))
        end=max(start,min(float(duration),float(item["end"])))
        if end<=start:continue
        if result and start<=result[-1]["end"]+1e-6:result[-1]["end"]=max(result[-1]["end"],end)
        else:result.append(dict(start=start,end=end))
    return result


def extent(intervals,duration):
    merged=union_intervals(intervals,duration)
    seconds=sum(x["end"]-x["start"] for x in merged)
    return dict(intervals=merged,seconds=round(seconds,4),fraction=round(seconds/duration,6) if duration else None)


def scan_statistics(a,b,scores,masks,combined,threshold,min_coverage):
    """Uses the actual ALL-pairs matrices, before per-window pruning/top-k."""
    songs=dict(a=a,b=b);factors={}
    eligible=np.zeros(combined.shape,dtype=bool)
    for i,wa in enumerate(a["windows"]):
        for j,wb in enumerate(b["windows"]):
            eligible[i,j]=min(wa["actual_duration"]/min(wa["padded_duration"],a["duration"]),
                              wb["actual_duration"]/min(wb["padded_duration"],b["duration"]))>=min_coverage
    for name,matrix in scores.items():
        valid=masks[name]&eligible
        passed=valid&(matrix>=threshold)
        entry=dict(valid_pairs=int(valid.sum()),screened_pairs=int(passed.sum()),
            screening_threshold=float(threshold),calibration="uncalibrated",
            score_quantiles={str(q):float(np.quantile(matrix[valid],q)) for q in (0.,.5,.9,1.)} if valid.any() else {},
            candidate_density=float(passed.sum()/valid.sum()) if valid.any() else None,
            sides={})
        for side,axis in (("a",1),("b",0)):
            indexes=np.flatnonzero(passed.any(axis=axis))
            available=np.flatnonzero(valid.any(axis=axis))
            song=songs[side]
            entry["sides"][side]=dict(
                feature_exposure=extent([song["windows"][i] for i in available],song["duration"]),
                candidate_extent=extent([song["windows"][i] for i in indexes],song["duration"]),
                windows_with_candidates=len(indexes),windows_with_available_features=len(available))
        # Count near-ties on BOTH sides; a flat high field is weak localization.
        near_ties=[]
        for matrix_side,valid_side in ((matrix,valid),(matrix.T,valid.T)):
            for values,ok in zip(matrix_side,valid_side):
                v=values[ok]
                if len(v):near_ties.append(int(np.sum(v>=v.max()-.01)))
        entry["mean_near_best_partners"]=float(np.mean(near_ties)) if near_ties else None
        factors[name]=entry
    return dict(status="all_pairs_scanned",total_pairs=int(combined.size),
        eligible_pairs=int(eligible.sum()),factors=factors,
        screening=dict(threshold=threshold,min_actual_window_coverage=min_coverage),
        interpretation="screened retrieval extent; no musical or perceptual similarity guarantee",
        limitations=["window overlaps are unioned before coverage calculation",
                     "unmatched or unobserved is not proof of dissimilarity",
                     "high dense scores can indicate nonspecific/unreliable embeddings"])


def containment(a,b):
    intersection=max(0.,min(a["end"],b["end"])-max(a["start"],b["start"]))
    return intersection/max(1e-9,min(a["end"]-a["start"],b["end"]-b["start"]))


def pattern_signature(item):
    """Predicted/proxy contour+onset signature; not a verified musical motif."""
    info=item.get("music_information",{}).get("a",[])
    sequence=[v for w in info for v in w.get("temporal",{}).get("sequence",[])]
    pitches=[v.get("pitch_interval") for v in sequence if v.get("pitch_interval") is not None]
    onset=[v.get("onset_strength") for v in sequence if v.get("onset_strength") is not None]
    if len(pitches)<2 and len(onset)<3:return None
    def select(values):
        return [values[int(i)] for i in np.linspace(0,len(values)-1,min(8,len(values)))] if values else []
    return digest(dict(contour=[int(np.sign(v)) for v in select(pitches)],
                       onset=[round(float(v),1) for v in select(onset)]))


def diverse_candidates(items,limit=6):
    # Prefer temporal extent and counterevidence as well as cosine peaks.
    if not items:return []
    ranked=sorted(items,key=lambda e:(-e["combined_cosine"],e["evidence_id"]))
    longest=max(items,key=lambda e:min(e[s]["end"]-e[s]["start"] for s in ("a","b")))
    def conflict(e):
        from .evidence import _ordered_info,sequence_comparison
        obs=sequence_comparison({s:_ordered_info(e,s,None) for s in ("a","b")})
        return sum(v["status"]=="available" and v["derived_agreement"]<v["interpretation_threshold"] for v in obs.values())
    priority=[ranked[0],longest,max(items,key=conflict),*ranked]
    selected=[]
    for item in priority:
        if any(item["evidence_id"]==x["evidence_id"] for x in selected):continue
        if any(min(containment(item[s],x[s]) for s in ("a","b"))>=.8 for x in selected):
            # Keep the longer chain instead of two views of the same alignment.
            old=next(x for x in selected if min(containment(item[s],x[s]) for s in ("a","b"))>=.8)
            if min(item[s]["end"]-item[s]["start"] for s in ("a","b"))>min(old[s]["end"]-old[s]["start"] for s in ("a","b")):
                selected[selected.index(old)]=item
            continue
        selected.append(item)
        if len(selected)>=limit:break
    return selected


def contour_relations(evidence):
    """Direction of relative pitch bins; avoids treating +1/-1 as near-equal."""
    for factor,key in (("pitch_intervals","pitch_interval"),("accompaniment_bass","bass_interval")):
        pairs=[]
        for a,b in zip(evidence["ordered_music"]["a"],evidence["ordered_music"]["b"]):
            aa=a["temporal"].get("sequence",[]);bb=b["temporal"].get("sequence",[])
            n=min(len(aa),len(bb))
            if n<3:continue
            for i,j in zip(np.linspace(0,len(aa)-1,n).astype(int),np.linspace(0,len(bb)-1,n).astype(int)):
                x,y=aa[i].get(key),bb[j].get(key)
                if x is not None and y is not None:pairs.append((float(x),float(y)))
        if len(pairs)>=2:
            signs=[(int(np.sign(x)),int(np.sign(y))) for x,y in pairs]
            evidence["temporal_comparison"][factor]=dict(status="available",
                derived_agreement=sum(x==y for x,y in signs)/len(signs),n_windows=len(evidence["ordered_music"]["a"]),
                paired_bins=len(signs),direction_pairs=signs,median_interval_difference=float(np.median([abs(x-y) for x,y in pairs])),
                degenerate_flat_contour=all(x==0 and y==0 for x,y in signs),
                method="relative-bin direction agreement; not verified transcription",calibration_status="uncalibrated",
                interpretation_threshold=.8,scope="approximate ordered predicted/proxy contours only")


def whole_song_evidence(comparison,songs,backend=None,limit=6,time_bins=6,reference=None,source_original_ids=None):
    if not songs or any(s not in songs for s in ("a","b")):raise ValueError("Whole-song evidence requires both song analyses")
    chosen=diverse_candidates(comparison["evidence"],limit)
    view={**comparison,"evidence":chosen}
    payload=compact_evidence(view,backend,songs,limit=limit,time_bins=time_bins)
    for item in payload["evidence"]:contour_relations(item)
    payload.update(format="whole_song_evidence_v1",protocol="song_reasoning_v1")
    # NMS/limits may further reduce details; summaries always use the full inventory.
    durations={s:float(songs[s]["duration"]) for s in ("a","b")}
    summary=dict(songs={},scan=copy.deepcopy(comparison.get("full_song_scan",dict(
        status="historical_candidates_only",reason="all-pairs statistics absent; cannot establish negative coverage"))),
        displayed_evidence_ids=[e["evidence_id"] for e in payload["evidence"]],
        retrieved_candidates=len(comparison["evidence"]),displayed_candidates=len(payload["evidence"]),
        returned_candidate_extent={},pattern_inventory={},reference_commonness=dict(status="unavailable",
            reason="no independent, identified reference corpus"),structure_role="context_only")
    for side in ("a","b"):
        song=songs[side]
        summary["songs"][side]=dict(duration_seconds=durations[side],analysis_windows=len(song["windows"]),
            analyzed_extent=extent(song["windows"],durations[side]),
            structure=copy.deepcopy(song.get("structure",dict(status="unavailable",segments=[]))))
        summary["returned_candidate_extent"][side]=extent([e[side] for e in comparison["evidence"]],durations[side])
    signatures=defaultdict(list)
    for e in comparison["evidence"]:
        signature=pattern_signature(e)
        if signature:signatures[signature].append(e)
    repeated=0
    for group in signatures.values():
        # Count disjoint occurrences, rather than overlapping 5-second hops.
        for side in ("a","b"):
            intervals=union_intervals([e[side] for e in group],durations[side])
            if len(intervals)>1:repeated+=1;break
    summary["pattern_inventory"]=dict(status="approximate_proxy" if signatures else "unavailable",
        estimated_signature_groups=len(signatures) if signatures else None,
        groups_with_separated_occurrences=repeated if signatures else None,
        method="sign of predicted interval bins and quantized onset shape; unioned occurrences",
        scope="returned candidates only; not number of independent musical ideas")
    if reference is not None:
        if reference.get("split")!="train":raise ValueError("Reference corpus must come from train only")
        if reference.get("backend_sha256")!=digest(payload["backend"]):raise ValueError("Reference backend mismatch")
        current=set(source_original_ids or [])
        observations=[]
        for signature in signatures:
            members=set(reference.get("patterns",{}).get(signature,[]))-current
            eligible=set(reference["original_ids"])-current
            observations.append(dict(signature=signature,matching_originals=len(members),eligible_originals=len(eligible),
                                     fraction=len(members)/len(eligible) if eligible else None))
        summary["reference_commonness"]=dict(status="reference_proxy_only",corpus_sha256=digest(reference),
            method=reference["method"],observations=observations,
            scope="recurrence among reference proxy features; cannot establish general musical commonness or uniqueness")
    payload["whole_song"]=summary
    payload["selection"].update(method="extent_conflict_and_score_diversity_then_bilateral_nms",
        omitted_candidates=max(0,len(comparison["evidence"])-len(payload["evidence"])))
    return payload


def information_removed(payload):
    removed=copy.deepcopy(payload);removed["evidence"]=[]
    removed["retrieval"]=dict(status="information_removed",matrix_maxima={})
    w=removed["whole_song"]
    w.update(scan=dict(status="information_removed"),
        returned_candidate_extent={s:dict(status="unavailable",intervals=[],seconds=None,fraction=None) for s in ("a","b")},
        pattern_inventory=dict(status="unavailable"),retrieved_candidates=0,displayed_candidates=0,
        displayed_evidence_ids=[],reference_commonness=dict(status="unavailable",reason="removed"))
    for entry in w["songs"].values():
        entry.update(analysis_windows=0,analyzed_extent=dict(status="unavailable"),structure=dict(status="unavailable",segments=[]))
    return removed


def reference_corpus(records,backend):
    """Each independently identified TRAIN original contributes at most once."""
    patterns=defaultdict(set);ids=set()
    for record in records:
        if record["split"]!="train":raise ValueError("Test/validation originals cannot fit a reference bank")
        sid=record["original_id"]
        if sid in ids:raise ValueError("Duplicate original in reference bank")
        ids.add(sid)
        for window in record["song"]["windows"]:
            signature=pattern_signature(dict(music_information=dict(a=[window["music_information"]])))
            if signature:patterns[signature].add(sid)
    return dict(split="train",original_ids=sorted(ids),backend_sha256=digest(backend),
        method="original-level recurrence of unvalidated contour/onset proxies",
        patterns={k:sorted(v) for k,v in patterns.items()})
