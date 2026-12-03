#!/usr/bin/env python3
"""Neural audio encode/decode through a RAVE TorchScript model.

Usage:
  music_rave.py MODEL INPUT OUTPUT [SAMPLE_RATE]

The model is a TorchScript RAVE v2 export. CUDA is used when torch sees a
device, otherwise the pass runs on the CPU. The launcher owns the interpreter,
LD_LIBRARY_PATH and the model directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def format_result(device: str, encoded_shape: tuple[int, ...], output: str) -> str:
    """Two-line summary in the format the `rave` launcher has always printed."""
    return f"device: {device}\nencoded z: {encoded_shape} | wrote {output}"


def encode_decode(
    model_path: str,
    audio_path: str,
    output_path: str,
    sample_rate: int = 48000,
) -> tuple[str, tuple[int, ...]]:
    """Encode the input to the RAVE latent and decode it back to audio."""
    import librosa
    import soundfile as sf
    import torch

    model = torch.jit.load(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.to(device)
    samples, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    tensor = torch.tensor(samples).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        encoded = model.encode(tensor)
        decoded = model.decode(encoded)
    sf.write(output_path, decoded[0, 0].cpu().numpy(), sample_rate)
    return device, tuple(encoded.shape)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("audio")
    parser.add_argument("output")
    parser.add_argument("sample_rate", nargs="?", type=int, default=48000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device, encoded_shape = encode_decode(
        args.model, args.audio, args.output, args.sample_rate
    )
    print(format_result(device, encoded_shape, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
