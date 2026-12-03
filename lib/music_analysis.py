#!/usr/bin/env python3
"""Key, tempo, beat, f0 and mastering analysis for the music-AI launchers.

Usage:
  music_analysis.py keybeat AUDIO
  music_analysis.py beats AUDIO
  music_analysis.py f0 [--notes] [--hop N] [--model tiny|full] AUDIO
  music_analysis.py master TARGET REFERENCE OUTPUT

The module is stdlib-only at import time: essentia, madmom, torch, torchcrepe,
soundfile and matchering load inside the command that needs them. The launchers
own the interpreter, the venv paths, LD_LIBRARY_PATH and HF_HOME.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Iterator, Sequence


def bpm_from_beats(beat_times: Sequence[float]) -> float:
    """Median beat interval as BPM; fewer than three beats cannot establish a tempo."""
    if len(beat_times) <= 2:
        return 0.0
    intervals = [
        beat_times[index + 1] - beat_times[index]
        for index in range(len(beat_times) - 1)
    ]
    return round(60 / statistics.median(intervals), 1)


def format_keybeat(key: tuple[str, str, float], bpm: float, beat_count: int) -> str:
    """One line in the format the `audio-analysis keybeat` launcher has always printed."""
    return (
        f"key: {key[0]} {key[1]} (conf {key[2]:.2f}) | "
        f"~{bpm} BPM | {beat_count} beats"
    )


def f0_rows(
    f0: Sequence[float],
    confidence: Sequence[float],
    sample_rate: int,
    hop: int,
    notes: bool = False,
) -> Iterator[str]:
    """Format confident f0 frames as `time frequency [midi]` rows."""
    step = hop / sample_rate
    for index, frequency in enumerate(f0):
        if confidence[index] < 0.5:
            continue
        if notes:
            midi = 69 + 12 * math.log2(float(frequency) / 440.0)
            yield f"{index * step:.3f} {frequency:.1f} {midi:.1f}"
        else:
            yield f"{index * step:.3f} {frequency:.1f}"


def analyse_keybeat(audio: str) -> tuple[tuple[str, str, float], float, int]:
    """Return the key, median-interval BPM and beat count for one audio file."""
    import essentia.standard as es

    signal = es.MonoLoader(filename=audio)()
    key = es.KeyExtractor()(signal)
    beats, _ = es.BeatTrackerMultiFeature()(signal)
    return key, bpm_from_beats(beats), len(beats)


def detect_beats(audio: str) -> tuple[float, list[float]]:
    """Return the madmom tempo estimate and beat times for one audio file."""
    # madmom 0.16 still probes the moved collections ABC; restore it before import.
    import collections
    import collections.abc

    collections.MutableSequence = collections.abc.MutableSequence

    import numpy as np
    from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor
    from madmom.features.tempo import TempoEstimationProcessor

    activations = RNNBeatProcessor()(audio)
    tempi = TempoEstimationProcessor(fps=100)(activations)
    bpm = float(np.mean([tempo for tempo, _ in tempi[:2]])) if len(tempi) else 0.0
    beats = DBNBeatTrackingProcessor(fps=100)(activations)
    return bpm, [float(beat) for beat in beats]


def estimate_f0(audio: str, hop: int, model: str):
    """Return the torchcrepe f0 curve, confidence curve and sample rate."""
    import soundfile as sf
    import torch
    import torchcrepe

    samples, sample_rate = sf.read(audio, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    tensor = torch.from_numpy(samples).unsqueeze(0)
    f0, confidence = torchcrepe.predict(
        tensor,
        sample_rate,
        hop_length=hop,
        fmin=50,
        fmax=2000,
        model=model,
        device="cpu",
        batch_size=128,
        return_periodicity=True,
    )
    return f0.numpy().squeeze(), confidence.numpy().squeeze(), sample_rate


def master_audio(target: str, reference: str, output: str) -> None:
    """Master `target` against `reference` and write the result to `output`."""
    import matchering as mg

    mg.process(
        target=target,
        reference=reference,
        results=[mg.pcm16(output)],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    keybeat = commands.add_parser("keybeat", help="print key, tempo and beat count")
    keybeat.add_argument("audio")

    beats = commands.add_parser("beats", help="print tempo and beat times")
    beats.add_argument("audio")

    f0 = commands.add_parser("f0", help="print the fundamental-frequency curve")
    f0.add_argument("--notes", action="store_true", help="append MIDI note numbers")
    f0.add_argument(
        "--hop",
        type=int,
        default=100,
        metavar="SAMPLES",
        help="torchcrepe hop length in samples (default: 100)",
    )
    f0.add_argument("--model", choices=("tiny", "full"), default="tiny")
    f0.add_argument("audio")

    master = commands.add_parser("master", help="master against a reference track")
    master.add_argument("target")
    master.add_argument("reference")
    master.add_argument("output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "keybeat":
        key, bpm, beat_count = analyse_keybeat(args.audio)
        print(format_keybeat(key, bpm, beat_count))
    elif args.command == "beats":
        bpm, beat_times = detect_beats(args.audio)
        print(f"bpm {bpm:.2f}")
        for beat in beat_times:
            print(f"{beat:.3f}")
    elif args.command == "f0":
        f0, confidence, sample_rate = estimate_f0(args.audio, args.hop, args.model)
        for row in f0_rows(f0, confidence, sample_rate, args.hop, args.notes):
            print(row)
    elif args.command == "master":
        master_audio(args.target, args.reference, args.output)
        print(f"mastered: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
