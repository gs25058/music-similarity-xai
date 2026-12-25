"""Loading of the pinned Qwen checkpoint."""

import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def generation_stop_args(processor):
    # The tokenizer ends a turn with <|im_end|>, but the generation config stops at <|endoftext|>.
    return dict(eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id)


def load_qwen(device="cpu", model_key="qwen4b"):
    """(model, processor, load metadata) for an entry of configs/model_versions.json."""
    started = time.perf_counter()
    torch.set_num_threads(2)
    spec = json.loads(Path("configs/model_versions.json").read_text())[model_key]
    path = Path(spec["local_dir"])
    actual = json.loads((path / "artifact_version.json").read_text())
    if any(actual[k] != spec[k] for k in ("repo_id", "revision")):
        raise ValueError("Qwen artifact revision mismatch")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    options = dict(local_files_only=True, dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    placement = None
    if spec.get("device_map") and device != "cpu":
        visible = torch.cuda.device_count()
        if visible < spec.get("min_gpus", 2):
            raise ValueError(
                f"{spec['repo_id']} needs {spec.get('min_gpus', 2)} visible GPUs, CUDA_VISIBLE_DEVICES gives {visible}"
            )
        model = AutoModelForImageTextToText.from_pretrained(
            path,
            device_map=spec["device_map"],
            **options,
            max_memory={i: spec.get("max_memory_per_gpu", "44GiB") for i in range(visible)},
        )
        placement = dict(Counter(str(v) for v in model.hf_device_map.values()))
    else:
        model = AutoModelForImageTextToText.from_pretrained(path, **options).to(device)
    model.requires_grad_(False).eval()
    return (
        model,
        processor,
        dict(
            base_model=spec,
            model_load_seconds=round(time.perf_counter() - started, 4),
            gpu_name=torch.cuda.get_device_name(device) if device != "cpu" else None,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            device_placement=placement,
        ),
    )
