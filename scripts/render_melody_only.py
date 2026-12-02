"""Render the melody track alone for every train/validation item (teacher audio for melody distillation).

Each item's annotation holds its notes and its render spec (soundfont, programs, gain). The
teacher keeps the same melody notes, timing, program and soundfont and drops accompaniment,
bridge and bass, so its only difference from the training audio is the missing accompaniment.
Items without melody notes get no teacher. Test items are never rendered.
Writes <out>/audio/<stem>__melody.flac/.json and <out>/teacher_map.json {item audio: teacher audio}.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ACCOMPANIMENT_ROLES = ("accompaniment", "bridge", "bass")


def render_one(job):
    from src.data import materialize_record
    from src.render import Renderer
    audio, annotation, out = job
    target = Path(out)/"audio"/(Path(audio).stem+"__melody.flac")
    if target.exists():
        return audio, str(target.resolve())
    record = json.loads(Path(annotation).read_text())
    if not record.get("melody"):
        return audio, None
    spec = record.pop("render")
    melody_only = {**record, **{role: [] for role in ACCOMPANIMENT_ROLES}, "teacher_of": audio,
                   "teacher_policy": "melody_track_only_same_program_soundfont_gain"}
    renderer = Renderer("fluidsynth", audio_format="flac")
    written = materialize_record(melody_only, Path(out)/"audio", Path(audio).stem+"__melody", renderer, spec)
    return audio, written["audio"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/pop909_v2_subset300_20261121/manifest.json")
    p.add_argument("--out", default="data/pop909_v2_melody_only_20261201")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    m = json.loads(Path(args.manifest).read_text())
    items = {}
    for pair in m["pairs"]:
        if pair["split"] in ("train", "validation"):
            for side in ("a", "b"):
                items[pair[side]["audio"]] = pair[side]["annotation"]
    out = Path(args.out)
    (out/"audio").mkdir(parents=True, exist_ok=True)
    jobs = [(a, ann, str(out)) for a, ann in sorted(items.items())]
    print(f"{len(jobs)} train/validation items", flush=True)
    started, mapping = time.perf_counter(), {}
    os.environ["OMP_NUM_THREADS"] = "1"
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for i, (audio, teacher) in enumerate(pool.imap_unordered(render_one, jobs, chunksize=16), 1):
            mapping[audio] = teacher
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)} {time.perf_counter()-started:.0f}s", flush=True)
    (out/"teacher_map.json").write_text(json.dumps(dict(
        manifest=args.manifest, policy="melody_track_only_same_program_soundfont_gain", splits=["train", "validation"],
        teachers=mapping, without_melody=sum(v is None for v in mapping.values())), indent=0)+"\n")
    print(json.dumps(dict(items=len(mapping), rendered=sum(v is not None for v in mapping.values()),
                          without_melody=sum(v is None for v in mapping.values()),
                          seconds=round(time.perf_counter()-started))), flush=True)


if __name__ == "__main__":
    main()
