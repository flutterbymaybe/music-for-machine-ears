# Sage Experimental Modifications

This is a modified version of Music for Machine Ears (MME), originally by v3nommy:
https://github.com/v3nommy/Music-for-Machine-Ears

It remains under Music for Machine Ears License 1.0. The original copyright,
license, and attribution are preserved.

## 1.5.0-sage.5

Tamsin's boundary-fix patch, integrated (authorship: Tamsin; base
8ce4c4a; notes in `TAMSIN_BOUNDARY_FIX_NOTES.md`, 18 new tests in
`tests/test_spoken_boundaries.py`):

- pitch smoothing is partitioned by uninterrupted voiced runs
  (null/unvoiced/nonfinite frames and timestamp gaps break runs);
  compact points carry a passage-local `run_index` and endpoint
  anchors, so separate utterances are never smoothed into one contour
- invalid/unusable candidate timing (non-numeric, boolean, nonfinite,
  reversed, zero-length, out-of-range) is never scheduled into a
  passage diagnostic; it stays in the canonical record and summary,
  while runtime status remains visible immediately

## 1.5.0-sage.4

Confetti fix, tuned on Erin's real reading (see config block):
intensity reduction now uses a 0.55 s median with 1.4/0.7 ratio and a
0.3 s minimum gap. Measured on the Pride and Prejudice excerpt:
975 -> 306 intensity turns over 143 s (126 -> 40 in the first passage),
with pitch turns and word records unchanged (347 accepted, no prompt).

## 1.5.0-sage.3

Real-reading pass (Erin's Pride and Prejudice excerpt, local only):

- intensity turns median-smoothed (~250 ms) before the ratio rule;
  measured on the real reading: 264 -> 126 turns in the first passage,
  418 -> 219 in the last (still chatty; further tuning is evidence work)
- pitch contour turns median-smoothed over voiced neighbours;
  190 -> 110 turns in the last passage on the same reading
- voiced runs merge tracker dropouts <= 0.10 s (70 -> 38 runs there)
- `--initial-prompt` primes the speech transcriber and is recorded in
  settings; on this excerpt it fixed Netherville -> Netherfield but
  dropped words elsewhere (345 -> 330 accepted), so it stays optional
  and off by default — an honest trade, not a free win
- non-WAV input (e.g. .m4a) decodes via PyAV when ffmpeg is absent,
  so phone/voice files load without a manual conversion step

## 1.5.0-sage.2

Fix pass on 1.5.0-sage.1 after Tamsin's v2 bench review (local):

- transcription diagnostics scoped to the released passage: runtime
  state visible immediately, future candidate text/timestamps/counts
  deferred to their passage or the summary (whole-recording status)
- compact intensity envelope (`intensity_turns`, ratio-based) beside
  pitch turns, including unvoiced material; amplitude-scaled copies
  keep the same relative turns
- word support by interval overlap ([t, t+window]), falling back to the
  word's own waveform samples, so a short word between frame starts
  over exact silence is contradiction_silence, not accepted
- transcription status is a typed state (disabled / unavailable /
  failed / completed) separate from word yield; voiced-run ends are
  clipped to passage and recording bounds
- short final passage remains a documented exception to the grouping
  minimum (preference for selected cuts, not a guarantee)

## 1.5.0-sage.1

Added on top of 1.4.0-sage.1 (draft, local; spec in
`SPOKEN_WORD_SPEC_v0.1.md`, design review by Tamsin):

- a distinct spoken-word path (`--mode speech`): a `spoken_word`
  container beside `vocals`, never gated by the singing detector, whose
  acoustic analysis proceeds even when transcription is unavailable
- frame-level (50 ms) YIN-style pitch contour with voicing gaps left
  null (never interpolated), RMS intensity, and measured pauses as
  first-class events; methods and all thresholds recorded in the block
- faster-whisper word records retained with aligned start/end/probability
  and attached to spoken passages by time (also retained per segment in
  the 1.4 vocal transcript); acoustic bounds never move for a word
- passages cut on measured acoustic gaps (midpoint of gaps >= 0.6 s),
  with a 40 s ceiling; a pause crossing a passage boundary stays one
  event in the record and is revealed only by observed extent in
  `mme_next.py`, so later words and full pause durations never leak
- per-passage contour turns (>= 0.5 semitone), per-word timing at the
  listening surface, full tracks underneath inspectable; a spoken-word
  contour graph with pauses shaded
- privacy: recordings and all derived artefacts are git-ignored
  (see repository `.gitignore`); no audio is ever committed
- tests in `tests/test_spoken_word.py`: synthetic reading with known
  pitch/pause ground truth, amplitude-scaled control (level changes,
  performance must not), and spoken delivery no-leak at a crossing pause

Known limits: pitch tracker tuned for a single reading voice in quiet;
voice quality/timbre character is not represented; whisper words are an
alignment estimate, not a stopwatch (Tamsin). Nobody encodes "wistful"
as a floating-point number.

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
