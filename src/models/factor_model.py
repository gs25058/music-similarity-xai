"""Factor heads on MERT or DSP frames, their losses and the inference backend."""

import torch
from torch import nn
from torch.nn import functional as F

from src.data.midi import CHORD_QUALITIES
from src.features import FACTORS, INPUT_DIM, PITCH_BINS

OUTPUTS = {
    "pitch_intervals": {"melody_pitch": PITCH_BINS, "melody_onset": 1},
    "rhythm": {"beat": 1, "onset": 1},
    "harmony": {"chroma": 12, "chord_root": 13, "chord_quality": len(CHORD_QUALITIES) + 1},
    "accompaniment_bass": {"bass_pitch": PITCH_BINS, "bass_onset": 1},
}


class TemporalHead(nn.Module):
    def __init__(self, input_dim, outputs, hidden=64, embedding_dim=32):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(input_dim, hidden, 5, padding=2), nn.GELU(), nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU()
        )
        self.predictors = nn.ModuleDict({name: nn.Linear(hidden, size) for name, size in outputs.items()})
        self.projection = nn.Linear(hidden * 2, embedding_dim)

    def forward(self, frames, valid):
        z = self.temporal((frames * valid.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
        mask = valid.unsqueeze(-1).float()
        mean = (z * mask).sum(1) / mask.sum(1).clamp_min(1)
        # Mean absolute frame differences keep some temporal information in the pooled embedding.
        differences = F.pad(z[:, 1:] - z[:, :-1], (0, 0, 1, 0))
        changes = (differences.abs() * mask).sum(1) / mask.sum(1).clamp_min(1)
        embedding = F.normalize(self.projection(torch.cat([mean, changes], -1)), dim=-1)
        return dict(embedding=embedding, predictions={name: layer(z) for name, layer in self.predictors.items()})


class FactorModel(nn.Module):
    """One temporal head per factor.

    ``layer_mix`` maps a factor to MERT hidden-state indices; that factor then uses a learned softmax mix of the
    layer-normalised hidden states instead of the last layer.
    """

    def __init__(self, input_dim=INPUT_DIM, hidden=64, embedding_dim=32, layer_mix=None):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden=hidden, embedding_dim=embedding_dim)
        self.heads = nn.ModuleDict(
            {factor: TemporalHead(input_dim, tasks, hidden, embedding_dim) for factor, tasks in OUTPUTS.items()}
        )
        self.layer_mix = {f: sorted(int(l) for l in ls) for f, ls in (layer_mix or {}).items()}
        if any(f not in OUTPUTS for f in self.layer_mix):
            raise ValueError(f"Unknown factor in layer_mix: {self.layer_mix}")
        self.mix_layers = sorted({l for ls in self.layer_mix.values() for l in ls})
        if self.layer_mix:
            self.config["layer_mix"] = self.layer_mix
            self.mix_weights = nn.ParameterDict(
                {f: nn.Parameter(torch.zeros(len(ls))) for f, ls in self.layer_mix.items()}
            )

    def mixed(self, factor, layers):
        """Mix (B, len(mix_layers), T, D) hidden states, ordered as ``mix_layers``."""
        idx = [self.mix_layers.index(l) for l in self.layer_mix[factor]]
        x = F.layer_norm(layers[:, idx], layers.shape[-1:])
        w = torch.softmax(self.mix_weights[factor], 0)
        return (w[None, :, None, None] * x).sum(1)

    def forward(self, frames, valid, layers=None):
        if self.layer_mix and layers is None:
            raise ValueError(f"Model mixes encoder layers {self.mix_layers}; pass them as `layers`")
        return {
            factor: head(self.mixed(factor, layers) if factor in self.layer_mix else frames, valid)
            for factor, head in self.heads.items()
        }

    def layer_weights(self):
        return {f: dict(zip(ls, torch.softmax(self.mix_weights[f], 0).tolist())) for f, ls in self.layer_mix.items()}


def masked_prediction_loss(outputs, labels, valid):
    """Mean loss over tasks, each restricted to its annotated and valid frames."""
    losses = []
    for factor, out in outputs.items():
        for task, logits in out["predictions"].items():
            target = labels[task].to(logits.device)
            mask = labels[task + "_mask"].to(logits.device).bool() & valid.bool()
            if not mask.any():
                continue
            if task.endswith("pitch") or task in ("chord_root", "chord_quality"):
                loss = F.cross_entropy(logits[mask], target[mask].long())
            else:
                if target.ndim < logits.ndim:
                    target = target.unsqueeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits[mask], target[mask].float())
            losses.append(loss)
    zero = next(iter(outputs.values()))["embedding"].sum() * 0
    return torch.stack(losses).mean() if losses else zero


def load_factor_model(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = FactorModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def pair_loss(a, b, targets, masks):
    terms = []
    for i, factor in enumerate(FACTORS):
        if masks[:, i].any():
            cosine = (a[factor]["embedding"] * b[factor]["embedding"]).sum(-1)
            y = targets[:, i]
            loss = y * (1 - cosine).square() + (1 - y) * F.relu(cosine - 0.2).square()
            terms.append(loss[masks[:, i]].mean())
    zero = a[FACTORS[0]]["embedding"].sum() * 0
    return torch.stack(terms).mean() if terms else zero
