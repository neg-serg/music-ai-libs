#!/usr/bin/env python3
"""Audio-to-MIDI helpers and the transcribe-high pipeline.

Usage:
  music_transcribe.py denoise INPUT OUTPUT
  music_transcribe.py merge-midi DIRECTORY OUTPUT
  music_transcribe.py tempo AUDIO
  music_transcribe.py transcribe-high INPUT [-o OUTPUT] [--no-denoise] [--no-stems]

The host launcher supplies the per-step interpreters through MUSIC_AI_*_PYTHON
variables: noisereduce, mido, madmom_infer and basic-pitch live in different
venvs, so each step runs with the interpreter that can import it.
"""

from __future__ import annotations

import argparse
import glob
import os
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

FFMPEG_ENV = "MUSIC_AI_FFMPEG"
DENOISE_PYTHON_ENV = "MUSIC_AI_DENOISE_PYTHON"
DEMUCS_PYTHON_ENV = "MUSIC_AI_DEMUCS_PYTHON"
BP_BINARY_ENV = "MUSIC_AI_BP_BINARY"
BP_PYTHON_ENV = "MUSIC_AI_BP_PYTHON"
MIDI_PYTHON_ENV = "MUSIC_AI_MIDI_PYTHON"
OMNIZART_ENV = "MUSIC_AI_OMNIZART"
DEFAULT_SONG2MIDI_OUTPUT = Path("/tmp/song2midi")


def format_tempo(bpm: float | None) -> str:
    """A shell-friendly tempo value: a number or `?` when it cannot be inferred."""
    return "?" if bpm is None else str(bpm)


def default_high_output(input_path: Path) -> Path:
    """`<name>_high.mid`, the same default the shell pipeline used."""
    return Path(f"{input_path.with_suffix('')}_high.mid")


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


def _module_path() -> str:
    return str(Path(__file__).resolve())


def _run_denoise(python_path: str, input_path: Path, output_path: Path) -> None:
    subprocess.run(
        [
            python_path,
            _module_path(),
            "denoise",
            str(input_path),
            str(output_path),
        ],
        check=True,
    )


def _run_merge_midi(python_path: str, directory: Path, output_path: Path) -> bool:
    result = subprocess.run(
        [
            python_path,
            _module_path(),
            "merge-midi",
            str(directory),
            str(output_path),
        ],
        check=False,
    )
    return result.returncode == 0


def song2midi_command(
    binary: str,
    model: str,
    input_path: Path,
    output_dir: Path,
) -> list[str]:
    """The exact Omnizart argv, kept testable without the model."""
    return [
        binary,
        model,
        "transcribe",
        str(input_path),
        "-o",
        str(output_dir),
    ]


def run_song2midi(
    input_path: Path,
    output_dir: Path | None = None,
    model: str = "chord",
) -> Path:
    """Run Omnizart and return the output directory."""
    if not input_path.is_file():
        raise FileNotFoundError(f"no such file: {input_path}")
    binary = os.environ.get(OMNIZART_ENV)
    if not binary:
        raise RuntimeError(f"missing tool environment: {OMNIZART_ENV}")

    destination = output_dir or DEFAULT_SONG2MIDI_OUTPUT
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        song2midi_command(binary, model, input_path, destination),
        check=True,
    )
    return destination


def _run_tempo(python_path: str, audio_path: Path) -> str:
    result = subprocess.run(
        [python_path, _module_path(), "tempo", str(audio_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return "?"


def _run_demucs(python_path: str, work_dir: Path, audio_path: Path) -> Path:
    for flags in (["--two-stems=vocals"], []):
        result = subprocess.run(
            [
                python_path,
                "-m",
                "demucs",
                *flags,
                "-o",
                str(work_dir / "stems"),
                str(audio_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            break
    else:
        raise RuntimeError("demucs failed")

    candidates = sorted(
        path for path in (work_dir / "stems").rglob("htdemucs*") if path.is_dir()
    )
    if not candidates:
        raise RuntimeError("demucs wrote no stems")
    return candidates[0]


def _run_basic_pitch(binary: str, output_dir: Path, stem: Path) -> bool:
    result = subprocess.run(
        [
            binary,
            "--save-midi",
            "--model-serialization",
            "onnx",
            "--onset-threshold",
            "0.2",
            "--frame-threshold",
            "0.25",
            str(output_dir),
            str(stem),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def _require_tools(names: dict[str, str | None]) -> dict[str, str]:
    missing = [name for name, value in names.items() if not value]
    if missing:
        raise RuntimeError(
            "missing tool environment: " + ", ".join(sorted(missing))
        )
    return {name: value for name, value in names.items() if value}


def run_transcribe_high(
    input_path: Path,
    output_path: Path | None = None,
    denoise_enabled: bool = True,
    stems_enabled: bool = True,
) -> int:
    """Run the five-step pipeline, returning 0 on success and 1 on empty MIDI."""
    if not input_path.is_file():
        raise FileNotFoundError(f"no such file: {input_path}")

    tools = _require_tools(
        {
            DEMUCS_PYTHON_ENV: os.environ.get(DEMUCS_PYTHON_ENV),
            BP_BINARY_ENV: os.environ.get(BP_BINARY_ENV),
            BP_PYTHON_ENV: os.environ.get(BP_PYTHON_ENV),
            MIDI_PYTHON_ENV: os.environ.get(MIDI_PYTHON_ENV),
        }
    )
    denoise_python = os.environ.get(DENOISE_PYTHON_ENV)
    ffmpeg = os.environ.get(FFMPEG_ENV, "ffmpeg")
    output = output_path or default_high_output(input_path)
    tempo = "?"

    with tempfile.TemporaryDirectory(prefix="transcribe-high.") as tmp:
        work_dir = Path(tmp)
        print("[transcribe-high] 1/5 preparing audio (44.1k mono)")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(input_path),
                "-ar",
                "44100",
                "-ac",
                "1",
                str(work_dir / "input.wav"),
            ],
            check=True,
        )
        audio = work_dir / "input.wav"

        if (
            denoise_enabled
            and denoise_python
            and Path(denoise_python).is_file()
            and os.access(denoise_python, os.X_OK)
        ):
            print("[transcribe-high] 2/5 denoise (noisereduce)")
            denoised = work_dir / "denoised.wav"
            try:
                _run_denoise(denoise_python, audio, denoised)
            except subprocess.CalledProcessError:
                print("  (denoise skipped — it failed)")
            else:
                if denoised.is_file() and denoised.stat().st_size:
                    audio = denoised
                else:
                    print("  (denoise skipped — it failed)")
        else:
            print("[transcribe-high] 2/5 denoise — skipped (--no-denoise or no venv)")

        if stems_enabled:
            print("[transcribe-high] 3/5 stems (Demucs htdemucs_ft)")
            stem_dir = _run_demucs(tools[DEMUCS_PYTHON_ENV], work_dir, audio)
            print(f"  stems: {stem_dir}")
            inputs = sorted(stem_dir.rglob("*.wav"))
        else:
            print("[transcribe-high] 3/5 stems — skipped (--no-stems)")
            inputs = [audio]

        print(
            "[transcribe-high] 4/5 transcription "
            "(basic-pitch ONNX, thresholds 0.2/0.25)"
        )
        pitch_dir = work_dir / "bp"
        pitch_dir.mkdir()
        for stem in inputs:
            if not stem.is_file():
                continue
            if not _run_basic_pitch(tools[BP_BINARY_ENV], pitch_dir, stem):
                continue
            midi = sorted(pitch_dir.glob("*_basic_pitch.mid"))
            if midi:
                print(f"  ✓ {stem.stem} → {midi[0].name}")

        print("[transcribe-high] merging the stems into one MIDI")
        if not _run_merge_midi(tools[MIDI_PYTHON_ENV], pitch_dir, output):
            return 1

        print("[transcribe-high] 5/5 tempo (madmom)")
        tempo = _run_tempo(tools[BP_PYTHON_ENV], audio)
        print(f"  tempo: ~{tempo} BPM")

    print(f"[transcribe-high] done: {output} (tempo ~{tempo} BPM)")
    return 0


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

    song2midi = commands.add_parser(
        "song2midi", help="run Omnizart full-song transcription"
    )
    song2midi.add_argument("input", type=Path)
    song2midi.add_argument("-o", "--output", type=Path)
    song2midi.add_argument("--model", default="chord")

    pipeline = commands.add_parser(
        "transcribe-high", help="run the denoise/stems/basic-pitch pipeline"
    )
    pipeline.add_argument("input", type=Path)
    pipeline.add_argument("-o", "--output", type=Path)
    pipeline.add_argument("--no-denoise", action="store_true")
    pipeline.add_argument("--no-stems", action="store_true")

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
    elif args.command == "song2midi":
        try:
            run_song2midi(args.input, args.output, args.model)
        except (
            FileNotFoundError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as error:
            print(f"song2midi: {error}", file=sys.stderr)
            return 2
    elif args.command == "transcribe-high":
        try:
            return run_transcribe_high(
                args.input,
                args.output,
                denoise_enabled=not args.no_denoise,
                stems_enabled=not args.no_stems,
            )
        except (
            FileNotFoundError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as error:
            print(f"transcribe-high: {error}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
