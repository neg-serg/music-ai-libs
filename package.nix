# music-ai-libs — the payload libraries behind the music/audio-AI launchers
# (`music-embed`, `music-tags`, `music-describe`, `music-mtg-tags`,
# `moss-music`, `audio-analysis`, `audio-beats`, `pitch-f0`, `mt3`, `rave`, `rave-vc`,
# `song2midi`, `stems`, `stems-all`, `transcribe-high`, `tts-clone`). The launchers, the venv paths and the model directories stay in
# /etc/nixos: they are rendered from its module options. This package only
# ships the Python payloads and proves they compile.
{
  lib,
  runCommand,
  python3,
}:
runCommand "music-ai-libs" { } ''
  mkdir -p $out/lib
  # Copy the contents, not the store directory: `cp -r <dir> $out/lib` keeps the
  # source's read-only mode and the bytecode prefix below then cannot write.
  cp -r ${./lib}/. $out/lib/
  chmod -R u+w $out/lib
  # The gate a payload tree can have without torch, a model or a GPU: every
  # module parses. Bytecode goes to the build directory — the payload ships
  # sources, not __pycache__ — and the behaviour is covered by the suite.
  PYTHONPYCACHEPREFIX=$TMPDIR/pyc ${python3}/bin/python3 -m compileall -q -f $out/lib
''
