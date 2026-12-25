import argparse
import json
from pathlib import Path

import torch

from src.compare import analyze_song, compare_songs, public_song
from src.data.pop909 import prepare_pop909
from src.data.synthetic import prepare_synthetic
from src.evaluate import evaluate
from src.models.backends import make_backend
from src.train import train
from src.utils import save_json


def add_backend_arguments(p):
    p.add_argument("--backend", choices=["dsp", "merit", "ours"], default="dsp")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--melody-encoder", help="equivariant melody encoder checkpoint (implies --melody-comparison equivariant)"
    )
    p.add_argument(
        "--melody-comparison",
        choices=["embedding", "pitch_class_shift", "equivariant"],
        default="embedding",
        help="learned embedding, or pitch-class profile under the best of 12 shifts (ours only)",
    )


def add_render_arguments(p):
    p.add_argument("--renderer", choices=["oscillator", "fluidsynth"], default="oscillator")
    p.add_argument(
        "--disguise-levels", type=float, nargs="*", default=[], help="disguise strengths in [0, 1], one pair per level"
    )
    p.add_argument("--seed", type=int, default=42)


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m src", description="Factor-wise music similarity with time-aligned evidence"
    )
    commands = p.add_subparsers(dest="command", required=True)

    synth = commands.add_parser("synth", help="generate the synthetic corpus")
    synth.add_argument("--out", default="data/synthetic")
    synth.add_argument("--originals", type=int, default=12)
    synth.add_argument("--heldout-family", help="edit family used only for test originals")
    add_render_arguments(synth)

    pop909 = commands.add_parser("prepare-pop909", help="render POP909 pairs")
    pop909.add_argument("--pop909", required=True)
    pop909.add_argument("--out", required=True)
    pop909.add_argument("--max-originals", type=int, default=0)
    pop909.add_argument("--max-segments", type=int, default=0)
    pop909.add_argument(
        "--mined-negatives", type=int, default=0, help="number of same-progression, different-melody pairs"
    )
    pop909.add_argument("--audio-format", choices=["wav", "flac"], default="wav")
    pop909.add_argument("--workers", type=int, default=1)
    add_render_arguments(pop909)

    training = commands.add_parser("train", help="train the factor heads")
    training.add_argument("--manifest", required=True)
    training.add_argument("--out", required=True)
    training.add_argument("--backbone", choices=["dsp", "mert95"], default="mert95")
    training.add_argument("--epochs", type=int, default=2)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--prediction-weight", type=float, default=1.0)
    training.add_argument("--unfreeze-last", type=int, choices=[0, 2], default=0)
    training.add_argument("--init-checkpoint")
    training.add_argument("--device", default="cpu")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--max-pairs", type=int, default=0)
    training.add_argument("--max-windows-per-pair", type=int, default=0)
    training.add_argument("--smoke", action="store_true")
    training.add_argument("--layer-mix", type=json.loads, help='e.g. {"pitch_intervals": [2, 3, 4, 5, 6]}')
    training.add_argument("--patience", type=int, default=0, help="early stopping patience in epochs (0: off)")
    training.add_argument("--teacher-map", help="teacher_map.json from scripts.data.render_melody_only")
    training.add_argument("--distill-weight", type=float, default=1.0)

    evaluation = commands.add_parser("evaluate", help="factor metrics on a manifest split")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--out", required=True)
    evaluation.add_argument("--split", choices=["validation", "test"], default="test")
    evaluation.add_argument("--threshold", type=float, default=0.8)
    evaluation.add_argument("--max-pairs", type=int, default=0)
    evaluation.add_argument("--pairs-per-kind", type=int, default=0, help="random sample per pair kind (0: all)")
    evaluation.add_argument("--max-insertion-cases", type=int, default=0)
    evaluation.add_argument("--sample-seed", type=int, default=0)
    add_backend_arguments(evaluation)

    compare = commands.add_parser("compare", help="compare two audio files")
    compare.add_argument("a")
    compare.add_argument("b")
    compare.add_argument("--out", required=True)
    compare.add_argument("--window", type=float, default=10.0)
    compare.add_argument("--hop", type=float, default=5.0)
    compare.add_argument("--threshold", type=float, default=0.8)
    compare.add_argument("--top-k", type=int, default=20)
    compare.add_argument("--weights", type=json.loads, help='e.g. {"rhythm": 1, "harmony": 0.5}')
    add_backend_arguments(compare)
    return p


def backend_from(args):
    return make_backend(
        args.pop("backend"),
        args.pop("checkpoint"),
        args.pop("device"),
        args.pop("melody_comparison"),
        args.pop("melody_encoder"),
    )


def run_compare(a, b, out, window, hop, threshold, top_k, weights, backend):
    songs = [analyze_song(path, backend, window, hop) for path in (a, b)]
    comparison = compare_songs(*songs, backend, threshold, top_k, weights)
    save_json(
        out,
        dict(
            backend=backend.metadata(),
            songs=dict(zip("ab", map(public_song, songs))),
            comparison=comparison,
            analysis=dict(window_seconds=window, hop_seconds=hop, sample_rate=24000),
        ),
    )
    print(json.dumps(dict(report=str(Path(out).resolve()), candidates=len(comparison["evidence"]))))


def main():
    args = vars(build_parser().parse_args())
    command = args.pop("command")
    torch.set_num_threads(2)
    if command == "synth":
        print(json.dumps(dict(pairs=len(prepare_synthetic(**args)["pairs"]))))
    elif command == "prepare-pop909":
        print(json.dumps(dict(pairs=len(prepare_pop909(**args)["pairs"]))))
    elif command == "train":
        train(args.pop("manifest"), **args)
    elif command == "evaluate":
        backend = backend_from(args)
        print(json.dumps(evaluate(args.pop("manifest"), backend=backend, **args)["factor_metrics"]))
    else:
        backend = backend_from(args)
        run_compare(**args, backend=backend)


if __name__ == "__main__":
    main()
