#!/usr/bin/env python3
"""Split a track into HT-Demucs stems and lay them out for other tools.

Usage:
  music_stems.py FILE                 # 4 stems: vocals, drums, bass, other
  music_stems.py --stems 6 FILE       # + guitar, piano (htdemucs_6s, weaker model)
  music_stems.py -o DIR FILE
  music_stems.py --merge-rest FILE    # also write the mix minus vocals

The default output is ./<name>.stems — one flat directory, which is what
basic-pitch, transcribe-high and a DAW want, instead of demucs's own
out/<model>/<name>/ tree.

The host launcher supplies the demucs interpreter through
MUSIC_AI_DEMUCS_PYTHON and keeps the LD_LIBRARY_PATH/model wiring; this module
owns the pipeline and the layout.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

MODELS = {4: "htdemucs_ft", 6: "htdemucs_6s"}
DEMUCS_PYTHON_ENV = "MUSIC_AI_DEMUCS_PYTHON"


def model_for(stem_count: int) -> str:
    """The checkpoint for a supported stem count."""
    try:
        return MODELS[stem_count]
    except KeyError as error:
        raise ValueError(f"--stems must be 4 or 6 (got {stem_count})") from error


def default_output(input_path: Path) -> Path:
    """The flat `./<name>.stems` directory next to the caller's cwd."""
    return Path(f"{input_path.stem}.stems")


def instrumental_inputs(output_dir: Path) -> list[Path]:
    """Every stem except the vocal, sorted for deterministic ffmpeg arguments."""
    return sorted(
        path
        for path in output_dir.glob("*.wav")
        if path.is_file() and path.name != "vocals.wav"
    )


def run_demucs(demucs_python: str, model: str, work_dir: Path, input_path: Path) -> Path:
    """Run demucs into a temporary out/ tree and return the model's result directory."""
    subprocess.run(
        [
            demucs_python,
            "-m",
            "demucs",
            "-n",
            model,
            "--out",
            str(work_dir / "out"),
            str(input_path),
        ],
        check=True,
    )
    return work_dir / "out" / model / input_path.stem


def move_stems(source_dir: Path, output_dir: Path) -> None:
    """Flatten the demucs model directory into the caller-facing output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in source_dir.glob("*.wav"):
        if path.is_file():
            shutil.move(str(path), output_dir / path.name)


def write_instrumental(output_dir: Path) -> None:
    """Sum all non-vocal stems back into `instrumental.wav`."""
    inputs = instrumental_inputs(output_dir)
    if not inputs:
        return
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for path in inputs:
        command.extend(["-i", str(path)])
    command.extend(
        [
            "-filter_complex",
            f"amix=inputs={len(inputs)}:normalize=0",
            str(output_dir / "instrumental.wav"),
        ]
    )
    subprocess.run(command, check=True)


def run_pipeline(
    input_path: Path,
    output_dir: Path | None = None,
    stems: int = 4,
    merge_rest: bool = False,
) -> tuple[str, Path]:
    """Split one file, flatten the stems and optionally write the instrumental."""
    if not input_path.is_file():
        raise FileNotFoundError(f"no such file: {input_path}")

    model = model_for(stems)
    destination = output_dir or default_output(input_path)
    demucs_python = os.environ.get(DEMUCS_PYTHON_ENV, "python3")

    with tempfile.TemporaryDirectory(prefix="stems-all.") as work:
        source_dir = run_demucs(demucs_python, model, Path(work), input_path)
        if not source_dir.is_dir():
            raise RuntimeError(f"demucs wrote no stems (looked for {source_dir})")
        move_stems(source_dir, destination)

    if merge_rest:
        write_instrumental(destination)

    for path in sorted(destination.iterdir()):
        print(f"  {path.name}")
    print(f"stems-all: {model} -> {destination}", file=sys.stderr)
    return model, destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stems", type=int, choices=sorted(MODELS), default=4)
    parser.add_argument("-o", "--out-dir", type=Path)
    parser.add_argument("--merge-rest", action="store_true")
    parser.add_argument("input", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_pipeline(args.input, args.out_dir, args.stems, args.merge_rest)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"stems-all: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
