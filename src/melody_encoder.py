"""Transposition-equivariant melody encoder over pitch-class posteriors.

Input: (B, T, 12) pitch-class mass per frame (folded melody-pitch posterior; sums to the voiced
probability). Convolutions are circular along the pitch-class axis and share weights across it,
so rolling the input by k semitones rolls the (C, 12) output by k. Comparing two outputs under
the best of 12 cyclic shifts therefore makes the score exactly transposition-invariant, and the
chosen shift is a readable piece of evidence ("B matched A after moving k semitones").
"""
import torch
from torch import nn
from torch.nn import functional as F

PITCH_CLASSES = 12
UNVOICED_BIN = 84  # melody_pitch bins: 0..83 = MIDI 24..107, 84 = unvoiced


def fold_pitch_classes(prob):
    """(..., 85) melody-pitch probabilities -> (..., 12); bin i is pitch class i mod 12."""
    return prob[..., :UNVOICED_BIN].reshape(*prob.shape[:-1], UNVOICED_BIN//PITCH_CLASSES, PITCH_CLASSES).sum(-2)


class CircularConv(nn.Module):
    def __init__(self, cin, cout, pitch=3, time=5, dilation=1):
        super().__init__()
        self.pad = (dilation*(time-1)//2, pitch//2)
        self.conv = nn.Conv2d(cin, cout, (pitch, time), dilation=(1, dilation))

    def forward(self, x):  # x: (B, C, 12, T)
        x = F.pad(x, (self.pad[0], self.pad[0], 0, 0))                   # time: zero padding
        x = F.pad(x, (0, 0, self.pad[1], self.pad[1]), mode="circular")  # pitch class: circular
        return self.conv(x)


class EquivariantMelodyEncoder(nn.Module):
    def __init__(self, channels=32, out_channels=32):
        super().__init__()
        self.config = dict(channels=channels, out_channels=out_channels)
        self.blocks = nn.ModuleList([CircularConv(1, channels//2), CircularConv(channels//2, channels, dilation=2),
                                     CircularConv(channels, channels, dilation=4)])
        self.project = nn.Conv1d(2*channels, out_channels, 1)  # shared over pitch classes: keeps equivariance

    def forward(self, pc, valid):
        """pc: (B, T, 12), valid: (B, T) bool -> L2-normalised (B, out_channels, 12)."""
        x = pc.transpose(1, 2)[:, None]  # (B, 1, 12, T)
        for block in self.blocks:
            x = F.gelu(block(x))
        m = valid[:, None, None, :].float()
        mean = (x*m).sum(-1)/m.sum(-1).clamp_min(1)
        peak = x.masked_fill(m == 0, -1e4).amax(-1)
        z = self.project(torch.cat([mean, peak], 1))  # (B, out, 12)
        return F.normalize(z.flatten(1), dim=-1).view_as(z)


def shift_similarity(a, b):
    """a: (Na, C, 12), b: (Nb, C, 12) -> (Na, Nb) best cosine over 12 cyclic shifts of b, and the shift."""
    rolled = torch.stack([torch.roll(b, k, -1) for k in range(PITCH_CLASSES)])  # (12, Nb, C, 12)
    sims = torch.einsum("aci,kbci->kab", a, rolled)
    best, shift = sims.max(0)
    return best, torch.where(shift > 6, shift-12, shift)
