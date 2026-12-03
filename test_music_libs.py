#!/usr/bin/env python3
"""Unit tests for the music-AI payload libraries.

The libraries are stdlib-only at import time by design: the heavy wheels live in
the venv and are imported inside the functions that need them. That is what lets
this suite run without torch, a model or a GPU — it covers the parsing, tagging
and caching logic the launchers and the batch runs depend on.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

import music_analysis  # noqa: E402
import music_describe  # noqa: E402
import music_embed  # noqa: E402
import music_mt3  # noqa: E402
import music_mtg  # noqa: E402
import music_rave  # noqa: E402
import music_rave_vc  # noqa: E402
import music_roformer  # noqa: E402
import music_stems  # noqa: E402
import music_tags  # noqa: E402
import music_transcribe  # noqa: E402
import speech_clone  # noqa: E402


def ns(**overrides):
    """A Namespace shaped like the one music-tags' parser produces."""
    base = {
        "model": "m",
        "preset": "default",
        "labels": None,
        "template": "{label}",
        "seconds": 30.0,
        "top": 5,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


class DescribeLabelsTest(unittest.TestCase):
    def test_split_normalise_and_dedupe(self):
        self.assertEqual(
            music_describe._labels("Dark, Techno / dark,  Ambient"),
            ["dark", "techno", "ambient"],
        )

    def test_bullets_are_stripped(self):
        self.assertEqual(music_describe._labels("- dark, * ambient"), ["dark", "ambient"])


class ParseTagsTest(unittest.TestCase):
    def test_structured_answer(self):
        tags = music_describe.parse_tags(
            "GENRES: dark, techno | MOODS: tense | INSTRUMENTS: piano, synth"
        )
        self.assertEqual([t["label"] for t in tags["genre"]], ["dark", "techno"])
        self.assertEqual([t["label"] for t in tags["mood"]], ["tense"])
        self.assertEqual([t["label"] for t in tags["instrument"]], ["piano", "synth"])
        self.assertEqual(tags["genre"][0]["score"], 1.0)

    def test_bare_pipe_answer_is_read(self):
        tags = music_describe.parse_tags("dark, techno | tense | piano")
        self.assertEqual([t["label"] for t in tags["genre"]], ["dark", "techno"])
        self.assertEqual([t["label"] for t in tags["instrument"]], ["piano"])

    def test_prose_is_not_a_tag_set(self):
        self.assertEqual(
            music_describe.parse_tags("This is a dark techno track with a tense mood."),
            {},
        )

    def test_thirteen_distinct_fragments_are_rejected(self):
        many = ", ".join(f"label{i}" for i in range(13))
        self.assertEqual(
            music_describe.parse_tags(f"{many} | mood | instrument"),
            {},
        )

    def test_repeats_collapse_instead_of_rejecting(self):
        tags = music_describe.parse_tags("dark, dark, dark | tense | piano")
        self.assertEqual([t["label"] for t in tags["genre"]], ["dark"])


class TagsSettingsTest(unittest.TestCase):
    def test_preset_key_is_stable(self):
        self.assertEqual(
            music_tags.settings_key(ns(), ["a", "b"]),
            "m|default|{label}|30",
        )

    def test_custom_labels_change_the_key(self):
        key = music_tags.settings_key(ns(labels="x,y"), ["x", "y"])
        self.assertTrue(key.startswith("m|labels:x,y|"), key)

    def test_seconds_use_general_format(self):
        self.assertTrue(music_tags.settings_key(ns(seconds=60.5), []).endswith("|60.5"))

    def test_unknown_preset_exits(self):
        with self.assertRaises(SystemExit):
            music_tags.labels_for(ns(preset="no-such-preset"))

    def test_custom_labels_are_split_trimmed_and_empties_dropped(self):
        self.assertEqual(
            music_tags.labels_for(ns(labels="a, b ,,c")),
            ["a", "b", "c"],
        )

    def test_template_requires_the_placeholder(self):
        with self.assertRaises(SystemExit):
            music_tags.label_templates(ns(template="no placeholder here"))
        self.assertEqual(
            music_tags.label_templates(ns(template="{label} music, genre {label}")),
            ["{label} music", "genre {label}"],
        )


class DoneCacheTest(unittest.TestCase):
    def test_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(music_tags.load_done(Path(tmp) / "out.jsonl"), {})

    def test_records_and_garbage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {"path": "/a.flac", "mtime": 1, "size": 2, "settings": "s"}
                        ),
                        "not json",
                        json.dumps({"path": "/b.mp3", "mtime": 3, "size": 4}),
                    ]
                )
                + "\n"
            )
            done = music_tags.load_done(path)
            self.assertEqual(done["/a.flac"], (1, 2, "s"))
            # An older record carries no settings: it compares as different, so
            # a changed vocabulary re-tags instead of reusing stale labels.
            self.assertEqual(done["/b.mp3"], (3, 4, ""))


class MtgExcludedTest(unittest.TestCase):
    def test_relative_glob(self):
        self.assertTrue(
            music_mtg._excluded(Path("/music/jazz/a.flac"), Path("/music"), ["jazz/*"])
        )
        self.assertFalse(
            music_mtg._excluded(Path("/music/rock/a.flac"), Path("/music"), ["jazz/*"])
        )

    def test_outside_the_root_falls_back_to_the_file_name(self):
        self.assertTrue(
            music_mtg._excluded(Path("/elsewhere/a.flac"), Path("/music"), ["*.flac"])
        )

    def test_no_patterns(self):
        self.assertFalse(music_mtg._excluded(Path("/music/a"), Path("/music"), []))


if __name__ == "__main__":
    unittest.main()


class MtgModelsTest(unittest.TestCase):
    def test_head_files_follow_the_head_table(self):
        models = Path("/models")
        pb, json_path = music_mtg.head_files(models, "genre")
        self.assertEqual(pb, models / f"{music_mtg.HEADS['genre'][0]}.pb")
        self.assertEqual(json_path.suffix, ".json")

    def test_missing_lists_the_backbone_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = music_mtg.missing_files(root, ["genre"])
            self.assertEqual(missing[0], root / f"{music_mtg.BACKBONE}.pb")
            self.assertIn(root / f"{music_mtg.HEADS['genre'][0]}.pb", missing)
            self.assertIn(root / f"{music_mtg.HEADS['genre'][0]}.json", missing)

    def test_present_files_drop_out_of_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / f"{music_mtg.BACKBONE}.pb").touch()
            for path in music_mtg.head_files(root, "genre"):
                path.touch()
            self.assertEqual(music_mtg.missing_files(root, ["genre"]), [])

    def test_check_models_reports_both_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(music_mtg.check_models(root, ["genre"]), 1)
            (root / f"{music_mtg.BACKBONE}.pb").touch()
            for path in music_mtg.head_files(root, "genre"):
                path.touch()
            self.assertEqual(music_mtg.check_models(root, ["genre"]), 0)


class MtgCacheTest(unittest.TestCase):
    def test_settings_key_carries_everything_that_moves_the_numbers(self):
        self.assertEqual(
            music_mtg.settings_key("core", ["genre", "mood"], 30.0, None),
            "core|genre/mood|seconds=30|top=default",
        )
        self.assertEqual(
            music_mtg.settings_key("core", ["genre"], 10.5, 5),
            "core|genre|seconds=10.5|top=5",
        )

    def test_load_done_reads_records_and_skips_garbage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tags.jsonl"
            path.write_text(
                json.dumps({"path": "/a.flac", "mtime": 1, "size": 2, "settings": "s"})
                + "\nnot json\n"
            )
            self.assertEqual(music_mtg.load_done(path), {"/a.flac": (1, 2, "s")})

    def test_skip_file_is_a_sidecar(self):
        self.assertEqual(
            music_mtg._skip_file(Path("/out/tags.jsonl")),
            Path("/out/tags.failed.jsonl"),
        )

    def test_record_and_reload_skips_is_settings_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "a.flac"
            audio.write_bytes(b"x")
            out = root / "tags.jsonl"
            music_mtg._record_skip(audio, out, "one", "unreadable")
            skips = music_mtg._load_skips(out, "one")
            self.assertEqual(skips, {str(audio): (audio.stat().st_mtime_ns, 1)})
            # A different vocabulary makes the same file pending again.
            self.assertEqual(music_mtg._load_skips(out, "two"), {})

    def test_load_skips_ignores_garbage(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tags.jsonl"
            music_mtg._skip_file(out).write_text("not json\n")
            self.assertEqual(music_mtg._load_skips(out, "s"), {})


class AnalysisMathTest(unittest.TestCase):
    def test_bpm_uses_the_median_beat_interval(self):
        self.assertEqual(music_analysis.bpm_from_beats([0.0, 0.5, 1.0]), 120.0)
        self.assertEqual(music_analysis.bpm_from_beats([0.0, 0.4, 1.0, 1.4]), 150.0)

    def test_two_beats_do_not_establish_a_tempo(self):
        self.assertEqual(music_analysis.bpm_from_beats([0.0, 0.5]), 0.0)

    def test_keybeat_line_keeps_the_launcher_format(self):
        self.assertEqual(
            music_analysis.format_keybeat(("A", "minor", 0.91), 120.0, 4),
            "key: A minor (conf 0.91) | ~120.0 BPM | 4 beats",
        )

    def test_f0_rows_skip_low_confidence_frames(self):
        self.assertEqual(
            list(music_analysis.f0_rows([440.0, 220.0], [0.6, 0.4], 1000, 10)),
            ["0.000 440.0"],
        )

    def test_f0_notes_are_midi_numbers(self):
        self.assertEqual(
            list(music_analysis.f0_rows([440.0], [0.9], 1000, 10, notes=True)),
            ["0.000 440.0 69.0"],
        )


class AnalysisCliTest(unittest.TestCase):
    def test_beats_command_prints_bpm_and_times(self):
        output = StringIO()
        with (
            mock.patch.object(
                music_analysis, "detect_beats", return_value=(120.0, [0.0, 0.5])
            ),
            redirect_stdout(output),
        ):
            self.assertEqual(music_analysis.main(["beats", "track.wav"]), 0)
        self.assertEqual(output.getvalue(), "bpm 120.00\n0.000\n0.500\n")


class RaveCliTest(unittest.TestCase):
    def test_summary_keeps_the_launcher_format(self):
        self.assertEqual(
            music_rave.format_result("cpu", (1, 16, 10), "out.wav"),
            "device: cpu\nencoded z: (1, 16, 10) | wrote out.wav",
        )

    def test_cli_uses_the_default_sample_rate(self):
        output = StringIO()
        with (
            mock.patch.object(
                music_rave, "encode_decode", return_value=("cpu", (1, 16, 10))
            ) as encode_decode,
            redirect_stdout(output),
        ):
            self.assertEqual(
                music_rave.main(["model.ts", "in.wav", "out.wav"]),
                0,
            )
        encode_decode.assert_called_once_with("model.ts", "in.wav", "out.wav", 48000)
        self.assertEqual(
            output.getvalue(),
            "device: cpu\nencoded z: (1, 16, 10) | wrote out.wav\n",
        )


class Mt3CliTest(unittest.TestCase):
    def test_summary_keeps_the_launcher_format(self):
        self.assertEqual(
            music_mt3.format_result("cuda", 12, "out.mid"),
            "device: cuda\nnotes: 12\nsaved: out.mid",
        )

    def test_cli_uses_the_default_output(self):
        output = StringIO()
        with (
            mock.patch.object(
                music_mt3, "transcribe_to_midi", return_value=("cuda", 12)
            ) as transcribe,
            redirect_stdout(output),
        ):
            self.assertEqual(music_mt3.main(["track.wav"]), 0)
        transcribe.assert_called_once_with("track.wav", "/tmp/mt3-out.mid")
        self.assertEqual(
            output.getvalue(),
            "device: cuda\nnotes: 12\nsaved: /tmp/mt3-out.mid\n",
        )


class StemsPipelineTest(unittest.TestCase):
    def test_model_table_matches_the_stem_count(self):
        self.assertEqual(music_stems.model_for(4), "htdemucs_ft")
        self.assertEqual(music_stems.model_for(6), "htdemucs_6s")
        with self.assertRaises(ValueError):
            music_stems.model_for(5)

    def test_default_output_is_a_sibling_directory(self):
        self.assertEqual(
            music_stems.default_output(Path("/music/My Track.flac")),
            Path("My Track.stems"),
        )

    def test_instrumental_inputs_skip_the_vocal(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "vocals.wav").touch()
            (output / "drums.wav").touch()
            (output / "notes.txt").touch()
            self.assertEqual(
                music_stems.instrumental_inputs(output),
                [output / "drums.wav"],
            )

    def test_missing_input_returns_two(self):
        error = StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.wav"
            with redirect_stderr(error):
                self.assertEqual(music_stems.main([str(missing)]), 2)
        self.assertIn("no such file", error.getvalue())

    def test_pipeline_flattens_a_fake_demucs_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = root / "fake-demucs"
            fake.write_text(
                f"""#!{sys.executable}
import pathlib
import sys

model = ""
out = ""
audio = ""
args = sys.argv[1:]
index = 0
while index < len(args):
    if args[index] == "-n":
        model = args[index + 1]
        index += 2
    elif args[index] == "--out":
        out = args[index + 1]
        index += 2
    else:
        audio = args[index]
        index += 1
target = pathlib.Path(out) / model / pathlib.Path(audio).stem
target.mkdir(parents=True)
for name in ("vocals.wav", "drums.wav"):
    (target / name).touch()
"""
            )
            os.chmod(fake, 0o755)
            audio = root / "track.wav"
            audio.touch()
            destination = root / "result"
            with (
                mock.patch.dict(
                    os.environ, {music_stems.DEMUCS_PYTHON_ENV: str(fake)}
                ),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                model, output = music_stems.run_pipeline(audio, destination)
            self.assertEqual(model, "htdemucs_ft")
            self.assertEqual(output, destination)
            self.assertEqual(
                sorted(path.name for path in destination.iterdir()),
                ["drums.wav", "vocals.wav"],
            )


class TranscribePipelineTest(unittest.TestCase):
    def test_tempo_falls_back_to_a_question_mark(self):
        self.assertEqual(music_transcribe.format_tempo(None), "?")
        self.assertEqual(music_transcribe.format_tempo(120.0), "120.0")

    def test_tempo_command_prints_the_estimate(self):
        output = StringIO()
        with (
            mock.patch.object(
                music_transcribe, "estimate_tempo", return_value=120.0
            ) as estimate,
            redirect_stdout(output),
        ):
            self.assertEqual(music_transcribe.main(["tempo", "track.wav"]), 0)
        estimate.assert_called_once_with("track.wav")
        self.assertEqual(output.getvalue(), "120.0\n")

    def test_default_high_output_matches_the_old_shell(self):
        self.assertEqual(
            music_transcribe.default_high_output(Path("/music/a.mp3")),
            Path("/music/a_high.mid"),
        )

    def test_pipeline_reports_missing_tools(self):
        error = StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "track.wav"
            audio.touch()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                redirect_stderr(error),
            ):
                self.assertEqual(
                    music_transcribe.main(["transcribe-high", str(audio)]),
                    2,
                )
        self.assertIn("missing tool environment", error.getvalue())


class SpeechCloneCliTest(unittest.TestCase):
    def test_summary_keeps_the_launcher_format(self):
        self.assertEqual(speech_clone.format_result("out.wav"), "saved out.wav")

    def test_cli_passes_the_default_language(self):
        output = StringIO()
        with (
            mock.patch.object(speech_clone, "clone_voice") as clone_voice,
            redirect_stdout(output),
        ):
            self.assertEqual(
                speech_clone.main(["hello", "ref.wav", "out.wav"]),
                0,
            )
        clone_voice.assert_called_once_with("hello", "ref.wav", "out.wav", "ru")
        self.assertEqual(output.getvalue(), "saved out.wav\n")


class RaveVoiceConversionTest(unittest.TestCase):
    def test_model_name_resolves_under_the_model_dir(self):
        self.assertEqual(
            music_rave_vc.resolve_model("isis", Path("/models")),
            Path("/models/isis.ts"),
        )

    def test_model_path_with_a_slash_is_used_as_is(self):
        self.assertEqual(
            music_rave_vc.resolve_model("/other/model.ts", Path("/models")),
            Path("/other/model.ts"),
        )

    def test_result_line_keeps_the_shell_format(self):
        self.assertEqual(
            music_rave_vc.format_result(
                Path("/in.wav"), Path("/out.wav"), (1, 16, 10), 1.2, 48000
            ),
            "converted: /in.wav -> /out.wav (z (1, 16, 10), 1.20s @ 48000 Hz)",
        )


class RoformerTest(unittest.TestCase):
    def test_separator_command_is_stable(self):
        self.assertEqual(
            music_roformer.separator_command(
                "/venv/audio-separator", Path("/music/a.wav"), Path("/tmp/out"), "vocals"
            ),
            [
                "/venv/audio-separator",
                "--model_filename",
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                "--output_dir",
                "/tmp/out",
                "--single_stem",
                "vocals",
                "--use_native_fp16",
                "/music/a.wav",
            ],
        )

    def test_missing_separator_reports_the_env_var(self):
        error = StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "track.wav"
            audio.touch()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                redirect_stderr(error),
            ):
                self.assertEqual(music_roformer.main([str(audio)]), 2)
        self.assertIn(music_roformer.SEPARATOR_ENV, error.getvalue())


class Song2MidiTest(unittest.TestCase):
    def test_command_is_stable(self):
        self.assertEqual(
            music_transcribe.song2midi_command(
                "/venv/omnizart", "chord", Path("/music/a.wav"), Path("/tmp/out")
            ),
            [
                "/venv/omnizart",
                "chord",
                "transcribe",
                "/music/a.wav",
                "-o",
                "/tmp/out",
            ],
        )

    def test_missing_binary_reports_the_env_var(self):
        error = StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "track.wav"
            audio.touch()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                redirect_stderr(error),
            ):
                self.assertEqual(
                    music_transcribe.main(["song2midi", str(audio)]),
                    2,
                )
        self.assertIn(music_transcribe.OMNIZART_ENV, error.getvalue())


class EmbedLayerTest(unittest.TestCase):
    def test_explicit_request_wins(self):
        self.assertEqual(music_embed.resolve_layer("mert-v1-95M", 7), 7)

    def test_unknown_model_falls_back_to_the_default(self):
        self.assertEqual(
            music_embed.resolve_layer("no-such-model", None),
            music_embed.DEFAULT_LAYER,
        )

