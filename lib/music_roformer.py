#!/usr/bin/env python3
"""Vocal/instrumental separation through BS-RoFormer (audio-separator).

Usage:
  music_roformer.py INPUT [-o OUTDIR] [--two-stems vocals|instrumental]

The host launcher supplies the audio-separator executable through
MUSIC_AI_AUDIO_SEPARATOR and keeps the ROCm/LD_LIBRARY_PATH wiring.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
SEPARATOR_ENV = "MUSIC_AI_AUDIO_SEPARATOR"
DEFAULT_OUTPUT = Path("/tmp/stems")


def separator_command(
    separator: str,
    input_path: Path,
    output_dir: Path,
    two_stems: str,
) -> list[str]:
    """The exact audio-separator argv, kept testable without the model."""
    return [
        separator,
        "--model_filename",
        MODEL,
        "--output_dir",
        str(output_dir),
        "--single_stem",
        two_stems,
        "--use_native_fp16",
        str(input_path),
    ]


def run_separation(
    input_path: Path,
    output_dir: Path | None = None,
    two_stems: str = "vocals",
) -> Path:
    """Run BS-RoFormer and return the output directory."""
    if not input_path.is_file():
        raise FileNotFoundError(f"no such file: {input_path}")
    separator = os.environ.get(SEPARATOR_ENV)
    if not separator:
        raise RuntimeError(f"missing tool environment: {SEPARATOR_ENV}")

    destination = output_dir or DEFAULT_OUTPUT
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        separator_command(separator, input_path, destination, two_stems),
        check=True,
    )
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--two-stems", choices=("vocals", "instrumental"), default="vocals")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_separation(args.input, args.output, args.two_stems)
    except (
        FileNotFoundError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"stems: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
