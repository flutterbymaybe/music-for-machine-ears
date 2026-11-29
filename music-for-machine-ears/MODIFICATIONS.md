# Sage Experimental Modifications

This is a modified version of Music for Machine Ears (MME), originally by v3nommy:
https://github.com/v3nommy/Music-for-Machine-Ears

It remains under Music for Machine Ears License 1.0. The original copyright,
license, and attribution are preserved.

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
