"""Fetch SMP (Similar Music Pair) audio for evaluation only (run with .venv-ytdlp's yt-dlp on PATH).

The SMP dataset (mippia/SMP_dataset, MIT) ships annotations and YouTube links, not audio. The user
chose to obtain the audio from those links. Audio is used only to evaluate this project's models,
is never committed or redistributed (data/ is git-ignored), and the manifest records each source
URL, retrieval time and SHA-256. Unavailable videos are recorded, not substituted.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SR = 24000


def video_id(url):
    m = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", url)
    return m.group(1) if m else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/external/smp_dataset/smp_dataset.csv")
    p.add_argument("--out", default="data/smp_audio_20261202")
    p.add_argument("--ytdlp", default=".venv-ytdlp/bin/yt-dlp")
    p.add_argument("--pause", type=float, default=4.)
    args = p.parse_args()
    out = Path(args.out)
    (out/"raw").mkdir(parents=True, exist_ok=True)
    (out/"audio").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    links = {}
    for r in rows:
        for side in ("ori", "comp"):
            vid = video_id(r[f"{side}_link"])
            links.setdefault(vid, dict(video_id=vid, csv_link=r[f"{side}_link"], title=r[f"{side}_title"]))
    manifest_path = out/"manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(videos={})
    version = subprocess.run([args.ytdlp, "--version"], capture_output=True, text=True).stdout.strip()
    for i, (vid, info) in enumerate(sorted(links.items()), 1):
        done = manifest["videos"].get(vid)
        if done and done.get("status") == "ok":
            continue
        url = f"https://www.youtube.com/watch?v={vid}"
        raw = list((out/"raw").glob(f"{vid}.*"))
        status, error = "ok", None
        if not raw:
            r = subprocess.run([args.ytdlp, "-f", "bestaudio", "--no-playlist", "--no-progress", "-o",
                                str(out/"raw"/"%(id)s.%(ext)s"), url], capture_output=True, text=True)
            raw = list((out/"raw").glob(f"{vid}.*"))
            if r.returncode != 0 or not raw:
                status, error = "unavailable", (r.stderr.strip().splitlines() or ["unknown"])[-1][:300]
            time.sleep(args.pause)
        entry = dict(info, url=url, status=status, error=error, retrieved_at=time.strftime("%Y-%m-%dT%H:%M:%S"), yt_dlp=version)
        if status == "ok":
            flac = out/"audio"/f"{vid}.flac"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw[0]), "-ac", "1", "-ar", str(SR),
                            "-sample_fmt", "s16", str(flac)], check=True)
            entry.update(raw_file=raw[0].name, raw_sha256=sha256(raw[0]), audio=str(flac.resolve()),
                         audio_sha256=sha256(flac),
                         duration=float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                                        "csv=p=0", str(flac)], capture_output=True, text=True).stdout.strip()))
        manifest["videos"][vid] = entry
        manifest.update(usage="evaluation_only", source_dataset="mippia/SMP_dataset@465c30b15891f63f592cd62dd1f24f272874af21",
                        policy="audio obtained by the user's decision from the dataset's YouTube links; not committed or redistributed")
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False)+"\n")
        print(f"{i}/{len(links)} {vid} {status} {error or ''}", flush=True)
    ok = sum(v["status"] == "ok" for v in manifest["videos"].values())
    print(json.dumps(dict(videos=len(links), ok=ok, unavailable=len(links)-ok)))


if __name__ == "__main__":
    sys.exit(main())
