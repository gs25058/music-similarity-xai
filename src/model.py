import numpy as np
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .data import CHORD_QUALITIES, CHORD_VOCABULARY
from .features import FACTORS, INPUT_DIM, PITCH_BINS, frame_features

OUTPUTS = {
    "pitch_intervals": {"melody_pitch": PITCH_BINS, "melody_onset": 1},
    "rhythm": {"beat": 1, "onset": 1},
    "harmony": {"chroma": 12, "chord_root": 13, "chord_quality": len(CHORD_QUALITIES)+1},
    "accompaniment_bass": {"bass_pitch": PITCH_BINS, "bass_onset": 1},
}


class TemporalHead(nn.Module):
    def __init__(self, input_dim, outputs, hidden=64, embedding_dim=32):
        super().__init__()
        self.temporal = nn.Sequential(nn.Conv1d(input_dim, hidden, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU())
        self.predictors = nn.ModuleDict({name: nn.Linear(hidden, size) for name, size in outputs.items()})
        self.projection = nn.Linear(hidden*2, embedding_dim)

    def forward(self, frames, valid):
        z = self.temporal((frames * valid.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
        mask = valid.unsqueeze(-1).float()
        mean = (z*mask).sum(1) / mask.sum(1).clamp_min(1)
        # Temporal changes as well as mean; retain order information in the head.
        differences = F.pad(z[:, 1:]-z[:, :-1], (0, 0, 1, 0))
        changes = (differences.abs()*mask).sum(1)/mask.sum(1).clamp_min(1)
        embedding = F.normalize(self.projection(torch.cat([mean, changes], -1)), dim=-1)
        return dict(embedding=embedding, predictions={name: layer(z) for name, layer in self.predictors.items()})


LEGACY_CHORD_QUALITY_CLASSES = 5  # v1: maj/min/dim/aug + N
LEGACY_ENV = "MUSIC_XAI_ALLOW_LEGACY_CHORDS"


class FactorModel(nn.Module):
    """Per-factor heads. ``layer_mix`` ({factor: [MERT hidden-state indices]}) gives a factor a
    learned softmax mix of layer-normalised encoder layers instead of the default (last-layer) frames."""
    def __init__(self, input_dim=INPUT_DIM, hidden=64, embedding_dim=32, chord_quality_classes=None, layer_mix=None):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden=hidden, embedding_dim=embedding_dim)
        outputs = {factor: dict(tasks) for factor, tasks in OUTPUTS.items()}
        if chord_quality_classes is not None:  # only for reading legacy checkpoints
            outputs["harmony"]["chord_quality"] = chord_quality_classes
            self.config["chord_quality_classes"] = chord_quality_classes
        self.heads = nn.ModuleDict({factor: TemporalHead(input_dim, tasks, hidden, embedding_dim)
                                    for factor, tasks in outputs.items()})
        self.layer_mix = {f: sorted(int(l) for l in ls) for f, ls in (layer_mix or {}).items()}
        if any(f not in OUTPUTS for f in self.layer_mix):
            raise ValueError(f"Unknown factor in layer_mix: {self.layer_mix}")
        self.mix_layers = sorted({l for ls in self.layer_mix.values() for l in ls})
        if self.layer_mix:
            self.config["layer_mix"] = self.layer_mix
            self.mix_weights = nn.ParameterDict({f: nn.Parameter(torch.zeros(len(ls))) for f, ls in self.layer_mix.items()})

    def mixed(self, factor, layers):
        """layers: (B, len(mix_layers), T, D) in ``mix_layers`` order."""
        idx = [self.mix_layers.index(l) for l in self.layer_mix[factor]]
        x = F.layer_norm(layers[:, idx], layers.shape[-1:])
        w = torch.softmax(self.mix_weights[factor], 0)
        return (w[None, :, None, None]*x).sum(1)

    def forward(self, frames, valid, layers=None):
        if self.layer_mix and layers is None:
            raise ValueError(f"Model mixes encoder layers {self.mix_layers}; pass them as `layers`")
        return {factor: head(self.mixed(factor, layers) if factor in self.layer_mix else frames, valid)
                for factor, head in self.heads.items()}

    def layer_weights(self):
        return {f: dict(zip(ls, torch.softmax(self.mix_weights[f], 0).tolist())) for f, ls in self.layer_mix.items()}


def masked_prediction_loss(outputs, labels, valid):
    """Every task has its own annotation mask, intersected with audio validity."""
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
    # Return differentiable zero when no annotations are present.
    zero = next(iter(outputs.values()))["embedding"].sum() * 0
    return torch.stack(losses).mean() if losses else zero


def pair_loss(a, b, targets, masks):
    terms = []
    for i, factor in enumerate(FACTORS):
        if masks[:, i].any():
            cosine = (a[factor]["embedding"] * b[factor]["embedding"]).sum(-1)
            # Positive -> cosine 1; known dissimilar -> cosine <= .2.
            y = targets[:, i]
            loss = y*(1-cosine).square() + (1-y)*F.relu(cosine-.2).square()
            terms.append(loss[masks[:, i]].mean())
    zero = a[FACTORS[0]]["embedding"].sum()*0
    return torch.stack(terms).mean() if terms else zero


class LearnedBackend:
    name = "ours"
    supported = FACTORS

    def __init__(self, checkpoint, device="cpu", melody_comparison="embedding", melody_encoder=None):
        if melody_comparison not in ("embedding", "pitch_class_shift", "equivariant"):
            raise ValueError(melody_comparison)
        if (melody_comparison == "equivariant") != bool(melody_encoder):
            raise ValueError("The equivariant comparison needs --melody-encoder (and only it uses one)")
        self.melody_encoder = None
        if melody_encoder:
            from .melody_encoder import EquivariantMelodyEncoder
            enc = torch.load(melody_encoder, map_location=device, weights_only=True)
            self.melody_encoder = EquivariantMelodyEncoder(**enc["config"]).to(device).eval()
            self.melody_encoder.load_state_dict(enc["state_dict"])
            self.melody_encoder_meta = dict(path=str(melody_encoder), **enc["metadata"])
        self.device = device
        self.melody_comparison = melody_comparison
        # Factors whose vectors live on a 12-step pitch-class circle: compare_songs takes the best cyclic shift.
        self.cyclic_factors = ("pitch_intervals",) if melody_comparison != "embedding" else ()
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        self.meta = dict(ckpt["metadata"])
        config = dict(ckpt["config"])
        if self.meta.get("chord_vocabulary") != CHORD_VOCABULARY:
            import os
            if "chord_vocabulary" in self.meta or os.environ.get(LEGACY_ENV) != "1":
                raise ValueError(f"Checkpoint chord vocabulary {self.meta.get('chord_vocabulary', 'v1 (maj/min/dim/aug)')} "
                                 f"differs from {CHORD_VOCABULARY}; retrain the checkpoint, or set {LEGACY_ENV}=1 "
                                 "only to reproduce experiments frozen before 2026-11-16 (docs/DATA_STRATEGY.md 7)")
            # Reproduction only: v1 head, quality indices 0-3 = maj/min/dim/aug, 4 = N.
            config["chord_quality_classes"] = LEGACY_CHORD_QUALITY_CLASSES
            self.meta["chord_vocabulary"] = "v1_legacy:quality=maj,min,dim,aug+N(4)"
        self.supported = tuple(self.meta.get("trained_factors", FACTORS))
        self.model = FactorModel(**config).to(device)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.encoder = None
        if self.meta["backbone"] == "mert95":
            expected = self.meta.get("model_versions", {}).get("mert95")
            current = json.loads(Path("configs/model_versions.json").read_text())["mert95"]
            if expected is not None and expected != current:
                raise ValueError("Checkpoint MERT revision differs from current model manifest")
            from .backends import MertEncoder
            self.encoder = MertEncoder("95", device)
            if "encoder_state_dict" in ckpt:
                self.encoder.model.load_state_dict(ckpt["encoder_state_dict"], strict=True)
            self.encoder.eval()
        self.checkpoint = str(checkpoint)
        from .evidence import file_digest
        self.checkpoint_sha256=file_digest(checkpoint)

    @torch.no_grad()
    def encode(self, window):
        frames, valid, _ = frame_features(window.samples, window.valid_samples)
        if np.max(np.abs(window.samples)) < 1e-6 or window.valid_samples < 800:
            return {}, {"status": "unavailable", "reason": "silence_or_too_short"}
        layers = None
        if self.model.mix_layers:
            x, layers = self.encoder(window.samples, window.valid_samples, len(frames), layers=self.model.mix_layers)
        elif self.encoder:
            x = self.encoder(window.samples, window.valid_samples, len(frames))
        else:
            x = torch.tensor(frames[None], device=self.device)
        mask = torch.tensor(valid[None], device=self.device)
        outputs = self.model(x, mask, layers)
        emb = {factor: out["embedding"][0].cpu().numpy() for factor, out in outputs.items() if factor in self.supported}
        if self.cyclic_factors and "pitch_intervals" in emb:
            # bin i = MIDI 24+i, so i mod 12 is the pitch class; 84 = unvoiced
            from .melody_encoder import fold_pitch_classes
            pc = fold_pitch_classes(torch.softmax(outputs["pitch_intervals"]["predictions"]["melody_pitch"], -1))*mask[..., None]
            if self.melody_encoder is not None:
                # (C, 12) with pitch class last; compare_songs rolls the last axis
                emb["pitch_intervals"] = self.melody_encoder(pc, mask)[0].flatten().cpu().numpy()
            else:
                emb["pitch_intervals"] = pc[0].sum(0).cpu().numpy().astype(np.float32)
        info = dict(status="model_prediction_not_verified", source=self.meta["backbone"],
                    training_accompaniment_sources=self.meta.get("accompaniment_sources", []),
                    predictions={}, missing=["verified_main_melody", "verified_bass", "verified_chords"])
        temporal = {}
        for factor, out in outputs.items():
            if factor not in self.supported:
                info["predictions"][factor] = dict(status="unavailable", reason="no_training_supervision_for_factor")
                continue
            tasks = {}
            for task, value in out["predictions"].items():
                if task not in self.meta.get("trained_prediction_tasks", []):
                    tasks[task] = dict(status="unavailable", reason="no_prediction_supervision")
                    continue
                v = value[0][mask[0]]
                if task.endswith("pitch"):
                    pitch = v.argmax(-1).cpu().numpy()
                    temporal["pitch" if task == "melody_pitch" else "bass"] = np.where(pitch == 84, np.nan, pitch + 24)
                    voiced = pitch[pitch != 84] + 24
                    tasks[task] = dict(midi_median=float(np.median(voiced)) if len(voiced) else None,
                                       unvoiced_fraction=float(np.mean(pitch == 84)))
                elif task == "chroma":
                    temporal["chroma"] = torch.sigmoid(v).cpu().numpy()
                    tasks[task] = torch.sigmoid(v).mean(0).cpu().tolist()
                elif task in ("chord_root", "chord_quality"):
                    temporal[task] = v.argmax(-1).cpu().numpy()
                    tasks[task] = dict(class_histogram=torch.bincount(v.argmax(-1), minlength=v.shape[-1]).cpu().tolist())
                else:
                    if task in ("melody_onset", "bass_onset", "onset", "beat"):
                        temporal[task] = torch.sigmoid(v).squeeze(-1).cpu().numpy()
                    tasks[task] = dict(mean_probability=float(torch.sigmoid(v).mean()))
            info["predictions"][factor] = tasks
        from .evidence import temporal_observations
        info["temporal"] = temporal_observations(np.arange(int(mask.sum()))/20 + window.start,
            source="model_prediction_not_verified", **temporal)
        return emb, info

    def metadata(self):
        return dict(backend=self.name, checkpoint=self.checkpoint,checkpoint_sha256=self.checkpoint_sha256, supported=list(self.supported),
                    melody_comparison=self.melody_comparison,
                    melody_encoder=getattr(self, "melody_encoder_meta", None),
                    status="trained_smoke_model" if self.meta.get("smoke") else "trained_model",
                    training=self.meta)
