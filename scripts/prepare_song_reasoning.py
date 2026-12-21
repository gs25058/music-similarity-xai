"""Fresh audio -> full scan -> bilingual, inspectable reasoning proposals."""
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evidence import digest,file_digest
from src.qwen_data import write_jsonl,audit_source_groups
from src.song_scope import whole_song_evidence,reference_corpus,information_removed
from src.song_reasoning import draft_song_response,validate_song_response


def prepare(manifest,out,checkpoint,device="cpu",songformer_python=None):
    import torch
    torch.set_num_threads(2)
    from src.backends import make_backend
    from src.compare import analyze_song,compare_songs,public_song
    from src.structure import SongFormerStructure
    from src.train import assert_trainable
    manifest_path=Path(manifest);manifest=assert_trainable(json.loads(manifest_path.read_text()))
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError("Use a fresh output directory")
    out.mkdir(parents=True)
    backend=make_backend("ours",checkpoint,device)
    cases=[]
    kinds=("insertion","hard_negative","different_original","tempo","instrument","transpose")
    all_pairs=manifest["pairs"]+manifest.get("insertion_cases",[])
    for n,(group,ids) in enumerate(manifest["declared_source_groups"].items()):
        eligible=[p for p in all_pairs if set(p["original_ids"])<=set(ids)]
        kind=kinds[n%len(kinds)]
        chosen=next((p for p in eligible if p["kind"]==kind),eligible[0])
        cases.append(chosen)
    cache={}
    def song(path,struct=False):
        if path not in cache:
            cache[path]=analyze_song(path,backend)
        if struct and songformer_python and cache[path]["structure"]["status"]=="unavailable":
            from src.audio import load_audio
            cache[path]["structure"]=SongFormerStructure(songformer_python,device)(load_audio(path))
        return cache[path]
    reference_records=[]
    originals={}
    for p in manifest["pairs"]:
        if p["split"]=="train" and len(p["original_ids"])==1:
            originals.setdefault(p["original_ids"][0],p["a"]["audio"])
    for sid,path in originals.items():
        reference_records.append(dict(original_id=sid,split="train",song=song(path)))
    bank=reference_corpus(reference_records,backend.metadata())
    (out/"reference.json").write_text(json.dumps(bank,ensure_ascii=False,indent=2))
    rows=[]
    for i,p in enumerate(cases):
        paths={s:p[s]["audio"] if isinstance(p[s],dict) else p[s] for s in ("a","b")}
        songs={s:song(path,struct=p["kind"]=="insertion") for s,path in paths.items()}
        comparison=compare_songs(songs["a"],songs["b"],backend,threshold=.8,top_k=32)
        report=dict(backend=backend.metadata(),songs={s:public_song(v) for s,v in songs.items()},comparison=comparison)
        path=out/"pipeline_reports"/f"case_{i:03}.json";path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(report,ensure_ascii=False))
        payload=whole_song_evidence(comparison,songs,backend.metadata(),limit=4,time_bins=6,reference=bank,
                                   source_original_ids=p["original_ids"])
        base="song_"+digest(dict(paths=paths,ids=p["original_ids"],kind=p["kind"]))[:12]
        # Complete-information and deliberate no-information views; no hidden
        # score maxima/structure/latent audio survive the removal view.
        removed=information_removed(payload)
        for variant,view in (("original",payload),("information_removed",removed)):
            for language in ("ko_ko","en_ko","en_en"):
                inp=copy.deepcopy(view);inp["language_mode"]=language
                target=draft_song_response(inp);check=validate_song_response(target,inp)
                if not check["valid"]:raise ValueError(check)
                rows.append(dict(case_id=base+"_"+variant+"_"+language,base_case_id=base,variant=variant,
                    language_mode=language,source_group_id="sg_"+digest(sorted(next(ids for ids in manifest["declared_source_groups"].values() if set(p["original_ids"])<=set(ids))))[:12],
                    original_ids=p["original_ids"],split=p["split"],input=inp,target=target,
                    supervision=dict(claims=True,reasoning=True,explanation=True,verdict=variant=="information_removed"),
                    target_sources=dict(claims="observable_full_song_facts",reasoning="automatic_reviewable_argument_proposal",
                        explanation="automatic_reviewable_argument_proposal",
                        verdict="evidence_availability_definition" if variant=="information_removed" else "rule_provisional"),
                    review=dict(status="auto_generated",reviewer=None,notes="Logical salience and natural-language quality need human review"),
                    original_evidence=dict(report_path=str(path),report_sha256=file_digest(path)),
                    generation=dict(manifest_sha256=file_digest(manifest_path),method="fresh_audio_full_scan_then_reasoning_proposal",
                                    reference_sha256=digest(bank)),
                    evaluation_truth=dict(kind=p["kind"],factor_labels=p.get("targets",{}),verdict=None,
                                          verdict_source="not_human_annotated"),
                    human_rubric=dict(important_evidence_coverage=None,logical_adequacy=None,overclaiming=None,
                                      musical_salience=None,persuasiveness=None,translation_fidelity=None)))
        print(json.dumps(dict(case=i+1,split=p["split"],kind=p["kind"],rows=len(rows))),flush=True)
    audit=audit_source_groups(rows);write_jsonl(out/"dataset.jsonl",rows)
    (out/"summary.json").write_text(json.dumps(dict(**audit,rows=len(rows),human_approved=0,
        split_rows={s:sum(r["split"]==s for r in rows) for s in ("train","validation","test")},
        languages=["ko_ko","en_ko","en_en"],reference_originals=len(bank["original_ids"])),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--out",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--device",default="cpu");p.add_argument("--songformer-python")
    prepare(**vars(p.parse_args()))
