#!/usr/bin/env python3
"""RAVE voice conversion: encode with one model, decode with another.

Usage:
  music_rave_vc.py SRC_MODEL TGT_MODEL INPUT OUTPUT

Model names are resolved under MUSIC_AI_RAVE_MODEL_DIR; a path containing a
slash is used as-is. Both models must share latent dimensions.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

MODEL_DIR_ENV = "MUSIC_AI_RAVE_MODEL_DIR"
DEFAULT_MODEL_DIR = Path("/zero/ai/music/rave")
SAMPLE_RATE = 48000


def resolve_model(name_or_path: str, model_dir: Path) -> Path:
    """Use a path as-is, otherwise resolve a model basename under `model_dir`."""
    if "/" in name_or_path:
        return Path(name_or_path)
    return model_dir / f"{name_or_path}.ts"


def format_result(
    input_path: Path,
    output_path: Path,
    shape: tuple[int, ...],
    seconds: float,
    sample_rate: int,
) -> str:
    """The one-line summary the shell launcher has always printed."""
    return (
        f"converted: {input_path} -> {output_path} "
        f"(z {shape}, {seconds:.2f}s @ {sample_rate} Hz)"
    )


def convert_voice(
    source_model: Path,
    target_model: Path,
    input_path: Path,
    output_path: Path,
) -> tuple[tuple[int, ...], float, int]:
    """Encode with `source_model`, decode with `target_model` and write PCM16."""
    import librosa
    import soundfile as sf
    import torch

    samples, sample_rate = sf.read(str(input_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        samples = librosa.resample(
            samples, orig_sr=sample_rate, target_sr=SAMPLE_RATE
        )
        sample_rate = SAMPLE_RATE

    tensor = torch.from_numpy(samples).unsqueeze(0).unsqueeze(0)
    padding = (2048 - tensor.shape[-1] % 2048) % 2048
    if padding:
        tensor = torch.cat([tensor, torch.zeros(1, 1, padding)], -1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = torch.jit.load(str(source_model)).eval().to(device)
    target = torch.jit.load(str(target_model)).eval().to(device)
    tensor = tensor.to(device)
    with torch.no_grad():
        encoded = source.encode(tensor)
        decoded = target.decode(encoded, False)

    output = decoded.squeeze().cpu().numpy()
    sf.write(str(output_path), output, sample_rate, subtype="PCM_16")
    return tuple(encoded.shape), len(output) / sample_rate, sample_rate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source_model")
    parser.add_argument("target_model")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"no such file: {args.input}")
        model_dir = Path(
            os.environ.get(MODEL_DIR_ENV, str(DEFAULT_MODEL_DIR))
        )
        shape, seconds, sample_rate = convert_voice(
            resolve_model(args.source_model, model_dir),
            resolve_model(args.target_model, model_dir),
            args.input,
            args.output,
        )
    except (FileNotFoundError, RuntimeError, OSError) as error:
        print(f"rave-vc: {error}", file=sys.stderr)
        return 2
    print(format_result(args.input, args.output, shape, seconds, sample_rate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
