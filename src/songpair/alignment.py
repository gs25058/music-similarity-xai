"""Song-pair similarity matrices and Smith-Waterman alignment over them."""

from pathlib import Path

import numpy as np
import torch

FPS, HOP, WIN = 20, 1.0, 10.0
SCALES = (4.0, 6.0, 8.0, 10.0)
THETA, GAP, SHIFT_PENALTY, RHYTHM_WEIGHT = 1.0, 0.5, 0.5, 0.5
MAX_PASSAGES, BAND = 3, 3


class Songs:
    """Lazily embedded windows of precomputed song features (scripts.data.song_features)."""

    def __init__(self, directory, encoder, rhythm, device="cuda"):
        self.dir, self.enc, self.rhythm, self.device, self.cache = Path(directory), encoder, rhythm, device, {}

    def starts(self, seconds):
        return np.arange(0, max(seconds - WIN, 0) + 1e-6, HOP)

    def get(self, song):
        if song not in self.cache:
            self.cache[song] = self.embed(song)
        return self.cache[song]

    def embed(self, song):
        with np.load(self.dir / f"{song}.npz") as f:
            d = {k: f[k] for k in f.files}
        starts = self.starts(float(d["seconds"]))
        out = dict(starts=starts, emb={}, rhythm={})
        for L in SCALES:
            valid = window_mask(len(d["pc_mix"]), starts, L)
            out["emb"][L] = {
                route: self.batched(self.enc, cut_windows(d[key], starts, L), valid)
                for route, key in (("vocal", "pc_vocal"), ("mix", "pc_mix"))
            }
            out["rhythm"][L] = self.batched(
                lambda x, v: self.rhythm(x, v)["embedding"], cut_windows(d["mert_last"], starts, L), valid
            )
        half = [d["act_half"][int(s * 2) : int((s + WIN) * 2)] for s in starts]
        out["active"] = np.array([x.mean() >= 0.5 if len(x) else False for x in half])
        return out

    def batched(self, f, x, valid):
        return batched(f, x, valid, self.device)


def cut_windows(frames, starts, seconds):
    n, idx = int(seconds * FPS), (starts * FPS).astype(int)
    return np.stack([np.pad(frames[i : i + n], ((0, max(0, n - len(frames[i : i + n]))), (0, 0))) for i in idx]).astype(
        np.float32
    )


def window_mask(total, starts, seconds):
    return np.stack([np.arange(int(seconds * FPS)) < (total - i) for i in (starts * FPS).astype(int)])


def batched(f, x, valid, device, size=256):
    x, valid = torch.tensor(x, device=device), torch.tensor(valid, device=device)
    with torch.no_grad():
        return torch.cat([f(x[o : o + size], valid[o : o + size]) for o in range(0, len(x), size)]).cpu().numpy()


def route_matrix(a, b, L):
    """Best-of-12-shift cosine, its shift, and the mask of cells where both windows are vocal."""
    res = {}
    for route in ("vocal", "mix"):
        za, zb = a["emb"][L][route], b["emb"][L][route]
        stack = np.stack([np.einsum("acp,bcp->ab", za, np.roll(zb, k, -1)) for k in range(12)])
        res[route] = (stack.max(0), stack.argmax(0))
    both = a["active"][:, None] & b["active"][None, :]
    score = np.where(both, res["vocal"][0], res["mix"][0])
    shift = np.where(both, res["vocal"][1], res["mix"][1])
    return score, shift, both


def normalise(m, mask=None):
    """Double-centre and scale to unit variance, separately inside and outside the mask."""
    groups = [np.ones_like(m, bool)] if mask is None else [mask, ~mask]
    out = np.zeros_like(m)
    for g in groups:
        if g.sum() < 10:
            continue
        x = np.where(g, m, np.nan)
        with np.errstate(all="ignore"):
            row = np.nanmean(x, 1, keepdims=True)
            col = np.nanmean(x, 0, keepdims=True)
        c = x - row - col + np.nanmean(x)
        out[g] = (c / (np.nanstd(c) + 1e-9))[g]
    return np.nan_to_num(out)


def multi_scale_melody(a, b):
    return np.mean([normalise(*route_matrix(a, b, L)[::2]) for L in SCALES], 0)


def multi_scale_rhythm(a, b):
    return np.mean([normalise(a["rhythm"][L] @ b["rhythm"][L].T) for L in SCALES], 0)


def sw_table(norm, shift, theta=THETA, gap=GAP, change=SHIFT_PENALTY):
    """Smith-Waterman table and back-pointers (0 = start) with steps 1:1, 1:2 and 2:1.

    Uneven steps cost ``gap``; a change of transposition along the path costs ``change``.
    """
    n, m = norm.shape
    s = norm - theta
    h = np.zeros((n + 2, m + 2))
    back = np.zeros((n, m), int)
    sh = np.full((n + 2, m + 2), -1)
    sh[2:, 2:] = shift
    for i in range(n):
        opts = [np.zeros(m)]
        for di, dj in ((1, 1), (1, 2), (2, 1)):
            prev = h[i + 2 - di, 2 - dj : m + 2 - dj]
            prev_shift = sh[i + 2 - di, 2 - dj : m + 2 - dj]
            pen = change * ((prev_shift >= 0) & (prev_shift != shift[i]))
            opts.append(prev + s[i] - pen - (gap if (di, dj) != (1, 1) else 0))
        opts = np.stack(opts)
        back[i] = opts.argmax(0)
        h[i + 2, 2:] = opts.max(0)
    return h[2:, 2:], back


def smith_waterman(norm, shift, theta=THETA, gap=GAP, change=SHIFT_PENALTY):
    """Best local path as (score, [(i, j), ...])."""
    h, back = sw_table(norm, shift, theta, gap, change)
    i, j = np.unravel_index(h.argmax(), h.shape)
    score, path = float(h[i, j]), []
    while i >= 0 and j >= 0 and h[i, j] > 0:
        path.append((int(i), int(j)))
        k = back[i, j]
        if k == 0:
            break
        di, dj = ((1, 1), (1, 2), (2, 1))[k - 1]
        i, j = i - di, j - dj
    return score, path[::-1]


def through(norm, shift):
    """Score of the best local path passing through each cell."""
    fwd = sw_table(norm, shift)[0]
    bwd = sw_table(np.ascontiguousarray(norm[::-1, ::-1]), np.ascontiguousarray(shift[::-1, ::-1]))[0][::-1, ::-1]
    return fwd + bwd - (norm - THETA)


def densest_run(above):
    """(span, net) of the run maximising #above - #below; (None, 0) when nothing is above."""
    best, cur, cur_start = 0, 0, 0
    span = None
    for n, a in enumerate(above):
        if cur <= 0:
            cur, cur_start = 0, n
        cur += 1 if a else -1
        if cur > best:
            best, span = cur, (cur_start, n + 1)
    return span, best


def passage_paths(melody, shift, raw, q95):
    """Up to MAX_PASSAGES local paths, each with its densest run of cells at or above ``q95``."""
    work, out = melody.copy(), []
    for _ in range(MAX_PASSAGES):
        score, path = smith_waterman(work, shift)
        if score <= 0 or len(path) < 3:
            break
        span, net = densest_run([raw[i, j] >= q95 for i, j in path])
        out.append(dict(score=score, path=path, span=span, net=net))
        for i, j in path:
            work[max(0, i - BAND) : i + BAND + 1, max(0, j - BAND) : j + BAND + 1] = -10.0
    return out


def signed_shift(k):
    """Cyclic shift index to the transposition of B relative to A, in (-6, 6]."""
    t = int(-k) % 12
    return t - 12 if t > 6 else t
