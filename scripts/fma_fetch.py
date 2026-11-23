"""Extract selected MP3s from the official fma_full.zip (943 GB) with HTTP range requests.

Only the zip central directory and the chosen members are transferred. Each
file is written with its SHA-256; nothing here is added to Git.
"""
import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

FMA_FULL_URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (enough for zipfile)."""

    def __init__(self, url, retries=4):
        self.url, self.retries, self.pos, self.requests = url, retries, 0, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            if r.headers.get("Accept-Ranges") != "bytes":
                raise RuntimeError("Server does not support byte ranges")
            self.etag = r.headers.get("ETag")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos+offset if whence == 1 else self.size+offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size-self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos+n)-1
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == self.retries-1:
                    raise
                time.sleep(2**attempt)
        self.requests += 1
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_archive(url=FMA_FULL_URL, buffer_size=1 << 20):
    raw = HTTPRangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=buffer_size)), raw


def member_name(track_id):
    t = f"{int(track_id):06d}"
    return f"fma_full/{t[:3]}/{t}.mp3"


def available_track_ids(archive):
    ids = set()
    for name in archive.namelist():
        if name.endswith(".mp3"):
            ids.add(int(Path(name).stem))
    return ids


def _fetch_chunk(job):
    track_ids, out, url = job
    archive, raw = open_archive(url, buffer_size=8 << 20)
    for tid in track_ids:
        path = Path(out)/f"{int(tid):06d}.mp3"
        if not path.exists():
            with archive.open(member_name(tid)) as src, open(path.with_suffix(".part"), "wb") as dst:
                while chunk := src.read(8 << 20):
                    dst.write(chunk)  # zipfile verifies the member CRC-32 at end of stream
            path.with_suffix(".part").rename(path)
    return raw.requests


def fetch(track_ids, out, url=FMA_FULL_URL, workers=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    requests = 0
    if workers > 1:
        import multiprocessing
        chunks = [(list(track_ids)[i::workers], str(out), url) for i in range(workers)]
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            requests = sum(pool.map(_fetch_chunk, chunks))
    archive, raw = open_archive(url)
    records = []
    for tid in track_ids:
        path = out/f"{int(tid):06d}.mp3"
        if not path.exists():
            with archive.open(member_name(tid)) as src, open(path.with_suffix(".part"), "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)  # zipfile verifies the member CRC-32 at end of stream
            path.with_suffix(".part").rename(path)
        records.append(dict(track_id=int(tid), path=str(path), size=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(source=url, etag=raw.etag, archive_size=raw.size, http_requests=raw.requests+requests, files=records)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    idx = sub.add_parser("index")
    idx.add_argument("--out", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("--tracks", required=True, help="JSON list of track_id")
    get.add_argument("--out", required=True)
    get.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.cmd == "index":
        archive, raw = open_archive()
        ids = sorted(available_track_ids(archive))
        Path(args.out).write_text(json.dumps(dict(source=FMA_FULL_URL, etag=raw.etag, archive_size=raw.size,
                                                  http_requests=raw.requests, track_ids=ids))+"\n")
        print(len(ids), "tracks in archive;", raw.requests, "range requests")
    else:
        result = fetch(json.loads(Path(args.tracks).read_text()), args.out, workers=args.workers)
        Path(args.out, "fetch_manifest.json").write_text(json.dumps(result, indent=1)+"\n")
        print(len(result["files"]), "files;", result["http_requests"], "range requests")


if __name__ == "__main__":
    main()
