"""Review complete argument proposals; never approve or score on behalf of people."""
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.qwen_data import read_jsonl,write_jsonl,audit_source_groups
from src.song_reasoning import draft_song_response,validate_song_response
from src.song_evaluation import aggregate


def run(action,dataset=None,patches=None,report=None,out=None):
    if action=="score":
        result=json.loads(Path(report).read_text())
        result["metrics"]=aggregate(result["results"],read_jsonl(patches))
        Path(out).write_text(json.dumps(result,ensure_ascii=False,indent=2));return
    rows=read_jsonl(dataset)
    if action=="export":
        write_jsonl(out,[{k:r[k] for k in ("case_id","review","target","supervision","target_sources","human_rubric")} for r in rows]);return
    if action=="apply":
        lookup={r["case_id"]:r for r in rows};seen=set()
        for p in read_jsonl(patches):
            cid=p["case_id"]
            if cid not in lookup or cid in seen:raise ValueError("Unknown/duplicate case_id")
            seen.add(cid);row=lookup[cid]
            for key in ("review","target","supervision","target_sources","human_rubric"):
                if key in p:row[key]=copy.deepcopy(p[key])
            if row["review"]["status"]=="human_approved":
                if not row["review"].get("reviewer"):raise ValueError("An identified human reviewer is required")
                if row["supervision"].get("verdict") and row["target_sources"]["verdict"] not in ("human_reviewed","evidence_availability_definition"):
                    raise ValueError("Approved verdict needs a human judgment or an availability definition")
            proposed=draft_song_response(row["input"])
            proposed.update({k:v for k,v in row["target"].items() if v is not None})
            if not validate_song_response(proposed,row["input"])["valid"]:raise ValueError("Reviewed proposal violates evidence contract")
        audit_source_groups(rows);write_jsonl(out,rows);return
    if action=="view":
        folder=Path(out);folder.mkdir(parents=True,exist_ok=True)
        results={}
        if report:
            for r in json.loads(Path(report).read_text())["results"]:results[r["case_id"]]=r
        index=["# 전곡 근거·종합 판단 검수","","실제 생성 응답이 있으면 표시하고, 없으면 자동 학습 초안이라고 명시합니다. 사람 평가는 자동 입력하지 않습니다.","",
               "| 사례 | 분할 | 언어 | 표시 대상 |","| --- | --- | --- | --- |"]
        fence=chr(96)*3
        for r in rows:
            if report and r["case_id"] not in results:continue
            result=results.get(r["case_id"])
            target=result["attempts"][-1]["response"] if result else r["target"]
            kind="실제 Qwen 응답" if result else "자동 검수용 학습 초안"
            name=r["case_id"]+".md"
            index.append(f"| [{r['case_id']}]({name}) | {r['split']} | {r['language_mode']} | {kind} |")
            details=r["case_id"]+".input.json"
            (folder/details).write_text(json.dumps(r["input"],ensure_ascii=False,indent=2))
            text=[f"# {r['case_id']}","",kind,"","## 최종 설명","",
                target.get("explanation","응답 생성 또는 JSON 파싱에 실패했습니다.") if isinstance(target,dict) else "JSON 응답 없음","",
                "## 논거를 비교한 이유","",
                target.get("reasoning",{}).get("weighing","") if isinstance(target,dict) else "","",
                "## 주장·판단 JSON","",fence+"json",json.dumps(target,ensure_ascii=False,indent=2),fence,"",
                "## 검수 기준","","- 중요한 지지·반대 근거를 빠뜨렸는가?","- 근거를 비교한 이유와 결론의 범위가 논리적인가?",
                "- 예측과 실제 음악, 검색 범위와 전곡 유사성을 혼동했는가?","- 자료 없이 흔함·독창성을 주장했는가?",
                "- 사람이 납득할 수 있는가? 영어/한국어 조건에서 의미가 유지되는가?","",
                "## 전곡 근거","",f"[시간순 정보·전곡 범위·누락·출처의 전체 입력]({details})",""]
            if result:
                text += [f"의미·논리 검수 양식: {report}.human_review.jsonl 의 같은 case_id 행.","",
                    "검수자는 실제로 확인한 항목에만 1~5점을 기록합니다. overclaiming은 과장 여부의 true/false이며 미평가는 null로 둡니다.",
                    "review_status=human_approved 및 reviewer를 기록한 응답만 사람 평가에 포함됩니다.",""]
            (folder/name).write_text("\n".join(text))
        (folder/"index.md").write_text("\n".join(index))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["export","apply","view","score"])
    p.add_argument("--dataset");p.add_argument("--patches");p.add_argument("--report");p.add_argument("--out",required=True)
    run(**vars(p.parse_args()))
