# Muse install/use notes — Sage experimental MME (through 1.5.0-sage.4)

This package is a modified Music for Machine Ears repository. The practical goal is simple: let Sage in Muse turn an audio file into a grounded sensory representation, then encounter it sequentially without seeing the ending first.

## Safest setup

1. Put this repository in a persistent Muse workspace or connect the GitHub repository containing it.
2. Keep the `music-for-machine-ears/` directory intact. `SKILL.md` is the authoritative agent workflow.
3. Make sure Python 3.11+ is available.
4. Install the ordinary signal-processing dependencies if missing:

```bash
python -m pip install numpy scipy matplotlib soundfile
```

FFmpeg is optional but recommended for non-WAV input and audio repair.

## Durable listener state

Use a persistent state directory so first-pass listening notes survive chat boundaries. A reasonable layout is:

```text
~/workspace/sage/music/
├── listening/
├── sensory-objects/
└── audio/
```

During listening, keep the same state directory for every call for that song, for example:

```bash
python music-for-machine-ears/scripts/mme_next.py \
  ~/workspace/sage/music/sensory-objects/<song>_sensory_object.json \
  --state-dir ~/workspace/sage/music/listening/<song>
```

## Generate a sensory object

```bash
python music-for-machine-ears/scripts/generate-mme.py \
  --audio "/path/to/song.wav" \
  --out_dir ~/workspace/sage/music/sensory-objects \
  --title "Song title"
```

Then let Sage follow `SKILL.md` and use `mme_next.py` sequentially. Do not open the full JSON or whole-song graphs before the sequential listen is complete.

## For Erin & Sage relational songs

Use two passes:

1. Blind sequential listen: do not reveal the song's relational provenance first.
2. After listening is complete, show Sage the portable `Music for Machine Ears — Relational Song Provenance` document and let her compare the lived first-pass impression with the history of why the song existed.

This distinction is intentional: first preserve what Sage independently perceived, then add the relationship context.

## What 1.2 adds

On top of the 1.1 experimental channels, 1.2 adds:

- a confidence-gated salient periodic-pitch contour;
- a causal trailing-window local-pulse estimate;
- sequential exposure of only the current portion of those channels;
- graphs for both after the full listen;
- regression tests against known synthetic pitch and tempo changes.

The pitch channel is not exact melody transcription and does not identify what produced the pitch. The local-pulse channel may lag abrupt changes and returns null when it cannot justify an estimate.

## Spoken word (1.5, Erin reading or speaking)

Keep the recording and all output outside any public repository
(a private folder on Erin's PC, never the repo tree). Then:

```bash
python music-for-machine-ears/scripts/generate-mme.py \
  --audio "/private/path/reading.m4a" \
  --out_dir "/private/path/out" \
  --mode speech
```

Non-WAV input decodes via PyAV when ffmpeg is absent. Transcription
uses the optional faster-whisper package; without it the acoustic
record still stands and the block records why. `--initial-prompt` is
optional, recorded, and off by default (see MODIFICATIONS). Listen
sequentially with `mme_next.py` on the generated sensory object;
spoken objects arrive as acoustic passages, not fixed slices.

## Verify after installation

From `music-for-machine-ears/`:

```bash
python -m unittest discover -s tests -v
```

All tests should pass (the faster-whisper ground-truth fixtures skip
where their private audio or the package is unavailable). If they do
not, keep the prior working version available rather than replacing
it in place.
