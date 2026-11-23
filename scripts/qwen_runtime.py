"""Official Qwen loading and optional PEFT adapter shared by train/workers."""
import json
from pathlib import Path
import time
import os


def generation_stop_args(processor):
    # Pinned Qwen tokenizer ends an assistant turn with im_end (248046),
    # while GenerationConfig.from_model_config chooses endoftext (248044).
    # LMFE permits tokenizer.eos_token_id, so the IDs must agree explicitly.
    return dict(eos_token_id=processor.tokenizer.eos_token_id,pad_token_id=processor.tokenizer.pad_token_id)


def load_qwen(device="cpu",adapter=None,trainable=False,model_key=None):
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    started=time.perf_counter();torch.set_num_threads(2)
    registry=json.loads(Path("configs/model_versions.json").read_text())
    adapter_meta=json.loads((Path(adapter)/"training_meta.json").read_text()) if adapter else None
    spec=registry[model_key] if model_key else adapter_meta["base_model"] if adapter_meta else registry["qwen"]
    path=Path(spec["local_dir"])
    actual=json.loads((path/"artifact_version.json").read_text())
    if any(actual[k]!=spec[k] for k in ("repo_id","revision")):raise ValueError("Qwen artifact revision mismatch")
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    dtype=torch.float32 if device=="cpu" else torch.bfloat16
    placement=None
    if spec.get("device_map") and device!="cpu":
        # Too large for one card (e.g. 27B BF16 ~56 GB): one process spans the visible GPUs.
        if trainable:raise NotImplementedError(f"{spec['repo_id']}: multi-GPU LoRA training is not supported")
        visible=torch.cuda.device_count()
        if visible<spec.get("min_gpus",2):
            raise ValueError(f"{spec['repo_id']} needs {spec.get('min_gpus',2)} visible GPUs, CUDA_VISIBLE_DEVICES gives {visible}")
        model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=dtype,device_map=spec["device_map"],
            max_memory={i:spec.get("max_memory_per_gpu","44GiB") for i in range(visible)})
        from collections import Counter
        placement=dict(Counter(str(v) for v in model.hf_device_map.values()))
    else:
        model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=dtype).to(device)
    for p in model.parameters():p.requires_grad_(False)
    if adapter:
        from peft import PeftModel
        meta=adapter_meta
        if meta["base_model"]!=spec:raise ValueError("LoRA base-model revision mismatch")
        model=PeftModel.from_pretrained(model,adapter,is_trainable=trainable)
    model.train(trainable)
    return model,processor,dict(base_model=spec,adapter=str(adapter) if adapter else None,
                              model_load_seconds=round(time.perf_counter()-started,4),
                              gpu_name=torch.cuda.get_device_name(device) if device!="cpu" else None,
                              cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                              device_placement=placement,
                              gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if placement else None)
