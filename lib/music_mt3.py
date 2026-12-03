#!/usr/bin/env python3
"""Multi-instrument audio-to-MIDI transcription through mt3-infer.

Usage:
  music_mt3.py INPUT [OUTPUT]

The checkpoint cache is configured by the `mt3` launcher; this module only
owns the inference call and the stable output format.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

DEFAULT_OUTPUT = "/tmp/mt3-out.mid"


def format_result(device: str, notes: int, output: str) -> str:
    """Three-line summary in the format the `mt3` launcher has always printed."""
    return f"device: {device}\nnotes: {notes}\nsaved: {output}"


def transcribe_to_midi(audio_path: str, output_path: str) -> tuple[str, int]:
    """Transcribe one audio file and write the resulting MIDI file."""
    from mt3_infer import transcribe
    from mt3_infer.utils.audio import load_audio
    from mt3_infer.utils.midi import count_notes

    import torch

    audio, sample_rate = load_audio(audio_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    midi = transcribe(audio, sr=sample_rate, model="fast", device=device)
    notes = count_notes(midi)
    midi.save(output_path)
    return device, notes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio")
    parser.add_argument("output", nargs="?", default=DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device, notes = transcribe_to_midi(args.audio, args.output)
    print(format_result(device, notes, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
