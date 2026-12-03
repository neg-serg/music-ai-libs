#!/usr/bin/env python3
"""Zero-shot voice cloning through XTTS-v2.

Usage:
  speech_clone.py TEXT REFERENCE OUTPUT [--lang ru]

The launcher owns the venv, LD_LIBRARY_PATH and the model cache; this module
owns the synthesis call and the stable output line.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def format_result(output: str) -> str:
    """Output line in the format the `tts-clone` launcher has always printed."""
    return f"saved {output}"


def clone_voice(text: str, reference: str, output: str, language: str) -> None:
    """Synthesize `text` in the voice of `reference` into `output`."""
    from TTS.api import TTS

    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
    model.tts_to_file(
        text=text,
        speaker_wav=reference,
        language=language,
        file_path=output,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text")
    parser.add_argument("reference")
    parser.add_argument("output")
    parser.add_argument("--lang", default="ru")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    clone_voice(args.text, args.reference, args.output, args.lang)
    print(format_result(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
