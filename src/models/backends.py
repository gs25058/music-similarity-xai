"""Window backends: DSP features, the trained factor model and the public MERIT heads."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.midi import CHORD_VOCABULARY
from src.features import FACTORS, dsp_encode, frame_features
from src.models.factor_model import FactorModel
from src.models.melody_encoder import fold_pitch_classes, load_melody_encoder
from src.utils import file_digest


class DSPBackend:
    name = "dsp"
    supported = ("pitch_intervals", "rhythm", "harmony", "accompaniment_bass")
    status = "mixed_audio_proxy"

    def encode(self, window):
        return dsp_encode(window)

    def metadata(self):
        return dict(
            backend=self.name,
            status=self.status,
            supported=list(self.supported),
            limitations=["no_source_separation", "no_verified_chords", "no_phrase_labels"],
        )


# Adapted from AMAAI-Lab/MERIT (MIT), see THIRD_PARTY_NOTICES.md.
class MeritProjectionHead(nn.Module):
    def __init__(self, in_dim=5120, hidden_dim=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, out_dim, bias=False)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class MeritBackend:
    name, status = "merit", "public_pretrained"
    supported = ("melody", "rhythm", "timbre")
    extract_layers = (3, 4, 5, 6, 23)

    def __init__(self, device="cpu"):
        from src.models.mert import MertEncoder

        self.encoder = MertEncoder("330", device)
        spec = json.loads(Path("configs/model_versions.json").read_text())["merit_heads"]
        local = json.loads(Path("models/merit_heads/artifact_version.json").read_text())
        if any(local.get(key) != spec[key] for key in ("repo_id", "revision")):
            raise ValueError("MERIT heads do not match the pinned revision")
        self.heads = {}
        for factor, folder in zip(self.supported, ("head_mel", "head_rhy", "head_tim")):
            path = Path("models/merit_heads", folder, "best_head.pt")
            ckpt = torch.load(path, map_location=device, weights_only=True)
            if ckpt["in_dim"] != 5120:
                raise ValueError("MERIT public heads require 330M, 5120 input dimensions")
            head = MeritProjectionHead(ckpt["in_dim"], ckpt["hidden_dim"], ckpt["out_dim"])
            head.load_state_dict(ckpt["state_dict"], strict=True)
            self.heads[factor] = head.to(device).eval()

    @torch.no_grad()
    def encode(self, window):
        if window.valid_samples < 800 or np.max(np.abs(window.samples)) < 1e-6:
            return {}, dict(status="unavailable", reason="silence_or_too_short")
        hs = self.encoder.hidden_states(window.samples[: window.valid_samples])
        backbone = torch.cat([hs[layer].mean(1) for layer in self.extract_layers], dim=-1)
        emb = {factor: head(backbone)[0].cpu().numpy() for factor, head in self.heads.items()}
        return emb, dict(status="embedding_only")

    def metadata(self):
        specs = json.loads(Path("configs/model_versions.json").read_text())
        return dict(
            backend=self.name,
            status=self.status,
            supported=list(self.supported),
            backbone=specs["mert330"],
            heads=specs["merit_heads"],
            extract_layers=list(self.extract_layers),
            padding_policy="encode_actual_audio_only",
        )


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
            self.melody_encoder, metadata = load_melody_encoder(melody_encoder, device, with_metadata=True)
            self.melody_encoder_meta = dict(path=str(melody_encoder), **metadata)
        self.device = device
        self.melody_comparison = melody_comparison
        # Compared under the best of 12 cyclic shifts in compare_songs.
        self.cyclic_factors = ("pitch_intervals",) if melody_comparison != "embedding" else ()
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        self.meta = dict(ckpt["metadata"])
        if self.meta.get("chord_vocabulary") != CHORD_VOCABULARY:
            raise ValueError(
                f"Checkpoint chord vocabulary {self.meta.get('chord_vocabulary')} differs from {CHORD_VOCABULARY}"
            )
        self.supported = tuple(self.meta.get("trained_factors", FACTORS))
        self.model = FactorModel(**ckpt["config"]).to(device)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        self.encoder = None
        if self.meta["backbone"] == "mert95":
            expected = self.meta.get("model_versions", {}).get("mert95")
            current = json.loads(Path("configs/model_versions.json").read_text())["mert95"]
            if expected is not None and expected != current:
                raise ValueError("Checkpoint MERT revision differs from current model manifest")
            from src.models.mert import MertEncoder

            self.encoder = MertEncoder("95", device)
            if "encoder_state_dict" in ckpt:
                self.encoder.model.load_state_dict(ckpt["encoder_state_dict"], strict=True)
            self.encoder.eval()
        self.checkpoint = str(checkpoint)
        self.checkpoint_sha256 = file_digest(checkpoint)

    def forward(self, samples, valid_samples):
        """Encoder frames, valid-frame mask and head outputs of one window."""
        frames, valid, _ = frame_features(samples, valid_samples)
        layers = None
        if self.model.mix_layers:
            x, layers = self.encoder(samples, valid_samples, len(frames), layers=self.model.mix_layers)
        elif self.encoder:
            x = self.encoder(samples, valid_samples, len(frames))
        else:
            x = torch.tensor(frames[None], device=self.device)
        mask = torch.tensor(valid[None], device=self.device)
        return x, mask, self.model(x, mask, layers)

    @staticmethod
    def pitch_classes(outputs, mask):
        logits = outputs["pitch_intervals"]["predictions"]["melody_pitch"]
        return fold_pitch_classes(torch.softmax(logits, -1)) * mask[..., None]

    @torch.no_grad()
    def melody_posterior(self, samples, valid_samples):
        """(T, 12) melody pitch-class posterior and (T, D) encoder frames of one window."""
        x, mask, outputs = self.forward(samples, valid_samples)
        return self.pitch_classes(outputs, mask)[0].cpu().numpy(), x[0].cpu().numpy()

    @torch.no_grad()
    def encode(self, window):
        if np.max(np.abs(window.samples)) < 1e-6 or window.valid_samples < 800:
            return {}, {"status": "unavailable", "reason": "silence_or_too_short"}
        _, mask, outputs = self.forward(window.samples, window.valid_samples)
        emb = {factor: out["embedding"][0].cpu().numpy() for factor, out in outputs.items() if factor in self.supported}
        if self.cyclic_factors and "pitch_intervals" in emb:
            pc = self.pitch_classes(outputs, mask)
            if self.melody_encoder is not None:
                emb["pitch_intervals"] = self.melody_encoder(pc, mask)[0].flatten().cpu().numpy()
            else:
                emb["pitch_intervals"] = pc[0].sum(0).cpu().numpy().astype(np.float32)
        info = dict(
            status="model_prediction_not_verified",
            source=self.meta["backbone"],
            training_accompaniment_sources=self.meta.get("accompaniment_sources", []),
            predictions={},
            missing=["verified_main_melody", "verified_bass", "verified_chords"],
        )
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
                    voiced = pitch[pitch != 84] + 24
                    tasks[task] = dict(
                        midi_median=float(np.median(voiced)) if len(voiced) else None,
                        unvoiced_fraction=float(np.mean(pitch == 84)),
                    )
                elif task == "chroma":
                    tasks[task] = torch.sigmoid(v).mean(0).cpu().tolist()
                elif task in ("chord_root", "chord_quality"):
                    tasks[task] = dict(
                        class_histogram=torch.bincount(v.argmax(-1), minlength=v.shape[-1]).cpu().tolist()
                    )
                else:
                    tasks[task] = dict(mean_probability=float(torch.sigmoid(v).mean()))
            info["predictions"][factor] = tasks
        return emb, info

    def metadata(self):
        return dict(
            backend=self.name,
            checkpoint=self.checkpoint,
            checkpoint_sha256=self.checkpoint_sha256,
            supported=list(self.supported),
            melody_comparison=self.melody_comparison,
            melody_encoder=getattr(self, "melody_encoder_meta", None),
            status="trained_smoke_model" if self.meta.get("smoke") else "trained_model",
            training=self.meta,
        )


def make_backend(name="dsp", checkpoint=None, device="cpu", melody_comparison="embedding", melody_encoder=None):
    if melody_encoder:
        melody_comparison = "equivariant"
    if melody_comparison != "embedding" and name != "ours":
        raise ValueError("--melody-comparison applies only to the ours backend")
    if name == "dsp":
        return DSPBackend()
    if name == "merit":
        return MeritBackend(device)
    if name == "ours":
        if not checkpoint:
            raise ValueError("--checkpoint is required for ours")
        return LearnedBackend(checkpoint, device, melody_comparison, melody_encoder)
    raise ValueError(name)
