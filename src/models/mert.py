"""Pinned MERT-v1 encoder on the 20 Hz frame grid."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from src.features import FPS


class MertEncoder(nn.Module):
    """Pinned MERT-v1 checkpoint returning unpooled 20 Hz frames; only unpadded audio enters the model."""

    def __init__(self, size="95", device="cpu", model_dir=None):
        super().__init__()
        self.size, self.device_name = size, device
        self.model_dir = str(Path(model_dir or f"models/mert{size}").resolve())
        if not Path(self.model_dir, "config.json").exists():
            raise FileNotFoundError(f"Prepare official MERT first: python -m scripts.data.prepare_models mert{size}")
        expected_version = json.loads(Path("configs/model_versions.json").read_text())[f"mert{size}"]
        actual_version = json.loads(Path(self.model_dir, "artifact_version.json").read_text())
        if any(actual_version.get(key) != expected_version[key] for key in ("repo_id", "revision")):
            raise ValueError("Local MERT artifact does not match the pinned official revision")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_dir, local_files_only=True)
        # Newer torch versions store weight_norm tensors under parametrizations.
        state = torch.load(Path(self.model_dir, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        if hasattr(nn.utils.parametrizations, "weight_norm"):
            prefix = "encoder.pos_conv_embed.conv."
            for old, new in (
                ("weight_g", "parametrizations.weight.original0"),
                ("weight_v", "parametrizations.weight.original1"),
            ):
                if prefix + old in state:
                    state[prefix + new] = state.pop(prefix + old)
        self.model, loading = AutoModel.from_pretrained(
            self.model_dir, trust_remote_code=True, local_files_only=True, state_dict=state, output_loading_info=True
        )
        if loading["missing_keys"] or loading["unexpected_keys"] or loading.get("mismatched_keys"):
            raise ValueError(f"MERT checkpoint was not loaded exactly: {loading}")
        self.model = self.model.to(device).eval()
        self.model.config.apply_spec_augment = False
        expected = 768 if size == "95" else 1024
        if self.model.config.hidden_size != expected:
            raise ValueError(f"Expected official MERT-v1-{size}M ({expected} dims)")
        self.output_dim = expected
        for param in self.model.parameters():
            param.requires_grad_(False)

    def unfreeze_last(self, count):
        if count not in (0, 2):
            raise ValueError("Only frozen or last two blocks are supported")
        for p in self.model.parameters():
            p.requires_grad_(False)
        if count:
            for layer in self.model.encoder.layers[-count:]:
                for p in layer.parameters():
                    p.requires_grad_(True)

    def hidden_states(self, samples):
        x = self.processor(np.asarray(samples), sampling_rate=24000, return_tensors="pt")
        x = {key: value.to(self.device_name) for key, value in x.items()}
        return self.model(**x, output_hidden_states=True).hidden_states

    def forward(self, samples, valid_samples=None, total_frames=None, layers=None):
        """Last hidden layer (1, T, D) and, when requested, the hidden states ``layers`` (1, L, T, D)."""
        valid_samples = len(samples) if valid_samples is None else valid_samples
        if valid_samples < 800:
            raise ValueError("MERT needs at least 800 valid samples")
        grad = any(p.requires_grad for p in self.model.parameters())
        valid_frames = max(1, int(np.ceil(valid_samples / 24000 * FPS)))

        def grid(h):
            h = F.interpolate(h.transpose(1, 2), size=valid_frames, mode="linear", align_corners=False).transpose(1, 2)
            if total_frames and valid_frames < total_frames:
                h = F.pad(h, (0, 0, 0, total_frames - valid_frames))
            return h

        with torch.set_grad_enabled(grad and self.training):
            hs = self.hidden_states(samples[:valid_samples])
            last = grid(hs[-1])
            if layers is None:
                return last
            return last, torch.stack([grid(hs[l]) for l in layers], 1)
