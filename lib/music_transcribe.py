#!/usr/bin/env python3
"""Helpers for the transcribe-high audio-to-MIDI pipeline.

Usage:
  music_transcribe.py denoise INPUT OUTPUT
  music_transcribe.py merge-midi DIRECTORY OUTPUT
  music_transcribe.py tempo AUDIO

The host pipeline owns the venv selection: noisereduce, mido and madmom_infer
load inside the command that needs them. The module only owns the payloads.
"""

from __future__ import annotations

import argparse
import glob
import os
import statistics
from collections.abc import Sequence


def format_tempo(bpm: float | None) -> str:
    """A shell-friendly tempo value: a number or `?` when it cannot be inferred."""
    return "?" if bpm is None else str(bpm)


def denoise(input_path: str, output_path: str) -> None:
    """Reduce broadband noise and write a mono/stereo-preserving WAV."""
    import noisereduce as nr
    import soundfile as sf

    data, rate = sf.read(input_path)
    clean = nr.reduce_noise(y=data, sr=rate)
    sf.write(output_path, clean, rate)


def merge_midi(directory: str, output_path: str) -> int | None:
    """Merge basic-pitch MIDI files from `directory` into one type-1 MIDI file."""
    import mido

    paths = sorted(glob.glob(os.path.join(directory, "*_basic_pitch.mid")))
    if not paths:
        print("  no MIDI output — stopping")
        return None

    merged = None
    merged_count = 0
    for path in paths:
        try:
            source = mido.MidiFile(path)
            if merged is None:
                merged = mido.MidiFile(type=1, ticks_per_beat=source.ticks_per_beat)
            merged.tracks.extend(source.tracks)
            merged_count += 1
        except Exception as error:
            print(f"  skipping {path}: {error}")

    if merged is None:
        print("  no readable MIDI output — stopping")
        return None

    merged.save(output_path)
    print(f"  merged {merged_count} MIDI → {output_path}")
    return merged_count


def estimate_tempo(audio_path: str) -> float | None:
    """Estimate tempo from madmom downbeat activations; `None` on any failure."""
    from madmom_infer import models
    from madmom_infer.features.downbeats import (
        DBNDownBeatTrackingProcessor,
        RNNDownBeatProcessor,
    )

    try:
        processor = RNNDownBeatProcessor(model=models.downbeats_blstm())
        tracker = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)
        beats = list(tracker(processor(audio_path)))
        if len(beats) > 2:
            intervals = [
                beats[index + 1][0] - beats[index][0]
                for index in range(len(beats) - 1)
            ]
            return round(60 / statistics.median(intervals), 1)
    except Exception:
        return None
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    denoise_command = commands.add_parser("denoise", help="reduce background noise")
    denoise_command.add_argument("input")
    denoise_command.add_argument("output")

    merge = commands.add_parser("merge-midi", help="merge basic-pitch MIDI files")
    merge.add_argument("directory")
    merge.add_argument("output")

    tempo = commands.add_parser("tempo", help="print the estimated tempo")
    tempo.add_argument("audio")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "denoise":
        denoise(args.input, args.output)
    elif args.command == "merge-midi":
        if merge_midi(args.directory, args.output) is None:
            return 1
    elif args.command == "tempo":
        print(format_tempo(estimate_tempo(args.audio)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
