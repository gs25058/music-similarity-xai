"""FMA (Free Music Archive) track selection for the evaluation-only set.

Only licences that permit derivatives are used (CC0, CC BY, CC BY-SA, CC BY-NC,
CC BY-NC-SA). The licence is decided from ``license_url`` and cross-checked
against ``license_title``; ND, FMA-Limited, Public Domain Mark, other custom
terms and missing licences are excluded. Artists are split before any pair is
built, so one artist never appears in two splits.
"""
import re

import numpy as np

ALLOWED_LICENSES = ("cc0", "by", "by-sa", "by-nc", "by-nc-sa")
_LICENSE_URL = re.compile(r"^https?://(?:www\.)?creativecommons\.org/"
                          r"(?:licenses/(?P<cc>by|by-sa|by-nc|by-nc-sa|by-nd|by-nc-nd)/[^/]+/?(?:[^/]*/?)?|"
                          r"(?P<zero>publicdomain/zero)/1\.0/?)", re.I)
_ND_TITLE = re.compile(r"no\s*-?\s*deriv", re.I)
VOCAL_GENRES = ("Rock", "Pop", "Folk", "Soul-RnB", "Country", "Blues")
# Titles that suggest the track is itself a derivative or a duplicate of another recording.
DERIVATIVE_TITLE = re.compile(r"\b(re-?mix|rmx|cover|live|edit|version|instrumental|a\s?cappella|acapella|karaoke|"
                              r"reprise|demo|mash-?up|bootleg|mix|remaster(?:ed)?|dub|radio)\b", re.I)


def license_code(url, title=None):
    """Allowed licence code ('cc0', 'by', ...) or None if derivatives are not clearly permitted."""
    if not isinstance(url, str) or not url.strip():
        return None
    match = _LICENSE_URL.match(url.strip())
    if not match:
        return None
    code = "cc0" if match.group("zero") else match.group("cc").lower()
    if code not in ALLOWED_LICENSES:
        return None
    if isinstance(title, str) and _ND_TITLE.search(title):
        return None  # URL and title disagree: be conservative
    return code


def normalized_title(title):
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", str(title).lower())
    t = re.sub(r"\b(feat|ft)\.?\b.*", " ", t)
    return re.sub(r"[^0-9a-zㄱ-힣一-鿿]+", " ", t).strip()


def titles_similar(a, b, threshold=.8):
    from difflib import SequenceMatcher
    x, y = normalized_title(a), normalized_title(b)
    if not x or not y:
        return False
    return x == y or x in y or y in x or SequenceMatcher(None, x, y).ratio() >= threshold


def duration_seconds(value):
    if isinstance(value, str) and ":" in value:
        parts = [float(p) for p in value.split(":")]
        return sum(p*60**i for i, p in enumerate(reversed(parts)))
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def eligible_tracks(raw, genre_top, available=None, min_seconds=120, max_seconds=360, genres=VOCAL_GENRES):
    """Rows of raw_tracks that pass licence, genre, vocal, duration and title filters, with reasons counted."""
    reasons = {}
    keep = []
    for row in raw.itertuples(index=False):
        tid = int(row.track_id)
        why = None
        code = license_code(row.license_url, row.license_title)
        if code is None:
            why = "license_not_allowed_or_missing"
        elif available is not None and tid not in available:
            why = "audio_not_in_archive"
        elif genre_top.get(tid) not in genres:
            why = "genre_not_vocal_centred"
        elif str(getattr(row, "track_instrumental", 0)) not in ("0", "0.0", "False", "nan"):
            why = "marked_instrumental"
        elif not (min_seconds <= (duration_seconds(row.track_duration) or 0) <= max_seconds):
            why = "duration_out_of_range"
        elif DERIVATIVE_TITLE.search(str(row.track_title)) or not isinstance(row.artist_name, str):
            why = "derivative_title_or_no_artist"
        if why:
            reasons[why] = reasons.get(why, 0)+1
            continue
        keep.append(dict(track_id=tid, artist_id=int(row.artist_id), artist=row.artist_name,
                         album_id=None if row.album_id != row.album_id else int(row.album_id),
                         album=row.album_title if isinstance(row.album_title, str) else None,
                         title=row.track_title, genre_top=genre_top.get(tid), license=code,
                         license_url=row.license_url.strip(), license_title=row.license_title,
                         duration=duration_seconds(row.track_duration)))
    return keep, reasons


def split_artists(artist_ids, seed=42, fractions=(.6, .2, .2)):
    """Artist -> split, decided before any pair exists."""
    ids = sorted(set(artist_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_train, n_val = round(fractions[0]*len(ids)), round(fractions[1]*len(ids))
    return {a: "train" if i < n_train else "validation" if i < n_train+n_val else "test" for i, a in enumerate(ids)}


def select_pilot(tracks, count, seed=42):
    """One track per artist (fewer duplicate risks), deterministic sample, artist split attached."""
    rng = np.random.default_rng(seed)
    by_artist = {}
    for t in sorted(tracks, key=lambda t: t["track_id"]):
        by_artist.setdefault(t["artist_id"], []).append(t)
    artists = sorted(by_artist)
    rng.shuffle(artists)
    chosen = [by_artist[a][int(rng.integers(len(by_artist[a])))] for a in artists[:count]]
    split = split_artists([t["artist_id"] for t in chosen], seed)
    for t in chosen:
        t["split"] = split[t["artist_id"]]
    return sorted(chosen, key=lambda t: t["track_id"]), split


def audit_artist_split(tracks):
    seen = {}
    for t in tracks:
        if seen.setdefault(t["artist_id"], t["split"]) != t["split"]:
            raise ValueError(f"Artist leakage across splits: {t['artist']} ({t['artist_id']})")
    return True
