"""Download the pinned model artifacts of configs/model_versions.json."""

import argparse
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("components", nargs="+", choices=["mert95", "mert330", "merit_heads", "qwen", "qwen4b", "qwen27b"])
    args = p.parse_args()
    specs = json.loads(Path("configs/model_versions.json").read_text())
    for key in args.components:
        spec = specs[key]
        if key.startswith("mert"):
            allow = ["*.py", "config.json", "preprocessor_config.json", "pytorch_model.bin", "README.md"]
        elif key == "merit_heads":
            allow = ["head_*/best_head.pt", "README.md"]
        else:
            allow = ["*.json", "*.jinja", "*.txt", "*.safetensors", "README.md", "LICENSE"]
        for attempt in range(3):
            try:
                path = snapshot_download(
                    spec["repo_id"],
                    revision=spec["revision"],
                    local_dir=spec["local_dir"],
                    allow_patterns=allow,
                    ignore_patterns=["*fairseq*"],
                    max_workers=3,
                )
                break
            except (OSError, RuntimeError) as error:
                if attempt == 2:
                    raise
                print(f"Retrying {key}: {error}", flush=True)
                time.sleep(1)
        Path(path, "artifact_version.json").write_text(json.dumps(spec, indent=2) + "\n")
        print(key, path, spec["revision"], flush=True)


if __name__ == "__main__":
    main()
