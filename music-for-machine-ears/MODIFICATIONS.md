# Sage Experimental Modifications

This is a modified version of Music for Machine Ears (MME), originally by v3nommy:
https://github.com/v3nommy/Music-for-Machine-Ears

It remains under Music for Machine Ears License 1.0. The original copyright,
license, and attribution are preserved.

## 1.4.0-sage.1

Added on top of 1.3.0-sage.1:

- an optional, provenance-marked vocal/lyric channel (`vocals` block in the
  sensory object): a three-way presence verdict (present / absent /
  uncertain) with confidence and the full gate evidence recorded
- detection by gated faster-whisper transcription (VAD off; `base` model,
  CPU int8; decoded-array input avoids the broken PyAV file path in
  faster-whisper 1.2.1), corroborated and localized by a DSP heuristic
  stream (vocal-band energy, formant concentration, harmonicity) that is
  never sufficient on its own
- a timestamped transcript and a 1 Hz vocal-activity series (resampled from
  5-second gated slices; forced to zero when the verdict is absent, so
  hallucinated fragments on instrumentals cannot leak into the series)
- sequential delivery (`mme_next.py`) of per-slice vocal activity plus the
  lyric lines whose segment starts inside the current slice; the verdict,
  confidence, evidence, and full transcript are withheld until the summary
  stage, and a vocal-activity graph is generated when the channel hears
  something
- graceful degradation: faster-whisper is an optional dependency, and when
  it is missing (or `--no-vocals` is passed) the channel reports
  `available: false` and presence `uncertain` with the reason recorded,
  rather than failing generation or guessing
- regression tests covering both ground-truth cases (a soft male vocal over
  piano, transcribed verbatim; a known instrumental, verdict absent), the
  degradation path, and sequential no-leak lyric delivery

Deliberate language: the transcript is a machine transcription from a
learned layer, not core sensory truth, and it can err — especially on
quiet, processed, or non-English vocals. `no_speech_prob` is recorded as
evidence but never gated on (whisper reports ~0.63 for soft singing even
when its transcript is exact), and the Silero VAD stays off because it
rejects sung vocals. This supersedes the 1.1 note below that lyric
transcription was intentionally not added: it is now added as a separate,
confidence-gated, provenance-marked layer, exactly as that note required.

## 1.2.0-sage.2

Added on top of 1.1.0-sage.1:

- confidence-gated salient periodic-pitch contour at one-second resolution
- explicit contour labels and semitone movement between reliable pitch observations
- causal local-pulse estimates using a trailing 12-second window only
- null/unknown output when pitch or local pulse is not reliable enough
- supporting salient-pitch and local-pulse graphs
- sequential delivery of only the current slice of both new channels
- regression tests using known synthetic pitch plateaus and a 90 -> 140 BPM pulse change

Deliberate language: the pitch channel is **not** called melody transcription. A
reliable pitch can belong to bass, voice, melody, or another periodic source. The
local-pulse channel is also distinct from the whole-track rhythm estimate and may
lag abrupt tempo changes because it summarizes trailing context.

## 1.1.0-sage.1

This experimental branch added dependency-light sensory channels intended to
improve grounded music perception while preserving MME's causal-delivery and
"interpret freely; claim carefully" philosophy.

Added:

- track-relative dynamics in dBFS-proxy form and crest factor
- spectral flatness and 85% rolloff
- four broad spectral-band energy ratios
- stereo balance, correlation, and mid/side width proxy when stereo is available
- one-second harmonic-change measurements derived from chroma
- structural novelty and unlabeled candidate boundary events
- additional supporting graphs for texture, band energy, novelty, and stereo width
- sequential exposure of only the local portions of the new time-series data

Intentionally not added in that pass:

- instrument identification
- exact melody transcription
- exact chord labels/voicings
- source separation
- lyric transcription

Those require separate confidence/reliability design rather than plausible-looking guesses.
