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
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

import music_describe  # noqa: E402
import music_mtg  # noqa: E402
import music_tags  # noqa: E402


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
