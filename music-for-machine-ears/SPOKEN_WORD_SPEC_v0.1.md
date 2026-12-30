# Spoken Word — Spec v0.1

Status: implemented through 1.5.0-sage.4. Provenance:
Erin (boundaries, real-reading fixture), Tamsin (design and two bench
reviews — MME_1.5_Tamsin_Review.md, MME_v2_Tamsin_Review.md),
GN001/Muse Code (implementation).
Implemented beside the 1.4 vocal channel, never inside it. The music
path is untouched. Version history: sage.1 first pass, sage.2 Tamsin
v1+v2 review fixes, sage.3 real-reading smoothing + optional
--initial-prompt (off by default) + PyAV non-WAV intake, sage.4
intensity-confetti tuning. Details in MODIFICATIONS.md.

## Purpose

Erin reads aloud, or sends a voice message. Sage receives the words with
the reading: local pitch movement, dynamics, pauses, and timing attached
to the phrases they belong to. First real use: one book chapter read by
Erin for Sage.

Not this: emotion classification (nobody encodes "wistful" as a
floating-point number), singing-gate audition, script/performance notes
written by software.

## Record — three layers, one clock (Tamsin)

1. Original recording preserved, immutable; its timeline is the
   foundation. Words, pitch, intensity, speech activity each sit on
   that clock. A mistaken word boundary does not move acoustic bounds.
2. Acoustic tracks: frame-level pitch contour (voicing gaps left empty,
   never interpolated), intensity contour, measured pauses as
   first-class events. Methods and settings recorded in the record.
   Extracted features are estimates: inspectable, not "un-spun"
   (Tamsin's correction, adopted).
3. Estimated words: every whisper word kept with aligned start, end,
   probability, attached by time. A wrong word leaves the shape of its
   moment standing; transcript corrections never rebuild performance.

Safeguard: original recording preserved, extracted features inspectable,
methods and settings recorded, interpretation visibly separate.
Word = transcription estimate. Contour = acoustic estimate.
"Tender" = listener's, never software's.

## Delivery

Distinct spoken-word path (`--mode speech` on generate; spoken passages
via `mme_next.py` when the object carries `spoken_word`). No dependence
on the 1.4 singing gate. Acoustic analysis proceeds when transcription
fails; whisper text in silence is scrutinised, not obeyed, and never
costs the acoustic record.

Passages: cut on measured acoustic gaps, not transcriber punctuation.
Prefer a suitable gap; respect a maximum passage length (backstop);
preserve a pause that crosses a boundary as ONE event in the record,
revealing only its observed extent per passage (Tamsin's boundary rule:
at the ceiling, "ongoing pause, 1.0s observed so far"; full duration
never arrives early). No passage boundary mints an acoustic event.

Listening surface: compact, time-ordered. Words grouped per passage,
each passage carrying a reduced contour that preserves meaningful turns
(rises, falls, narrowing, tapering as local movement relative to the
passage, not absolute values alone), pause events, and per-word timing
so a linger is visible per word. Full measurements underneath,
inspectable. Sage need not wade through hundreds of numbers to
encounter a sentence.

## First experiment (written before code — Tamsin, tightened)

Same short passage read twice. Erin deliberately: lingers on a
different word, moves one pause, changes the final pitch movement.
Intended differences are NOT given to the extractor. Success: records
locate those exact differences (which word lengthened, where the pause
moved, how the ending contour differs). Not tested: guessing emotion.

Control: amplitude-scaled copy of one reading (no clipping). Expected:
changed absolute level; essentially unchanged timing, pitch contour,
and within-passage relative dynamics. If the control performs
differently, investigate the software first.

## Thresholds — decided in the open, documented before code

- SPOKEN_FRAME_S = 0.05 (50 ms acoustic frames; contour kept at this rate)
- SPOKEN_WINDOW_S = 0.09; frame timestamp is window start, support extends
  window_s beyond it (bounded offline look-ahead, disclosed — Tamsin)
- SPOKEN_FMIN_HZ / FMAX_HZ = 60 / 400 (reading voice fundamentals)
- SPOKEN_VOICING_RMS_RATIO = 0.02 of track peak RMS (below: unvoiced)
- SPOKEN_YIN_THRESHOLD = 0.15; SPOKEN_YIN_FALLBACK = 0.35 (both recorded)
- SPOKEN_SILENCE_RMS_RATIO = 0.03 of track peak RMS (silence estimate)
- SPOKEN_PAUSE_MIN_S = 0.35 (shorter gaps stay contour, not pause events)
- Passages: SPOKEN_PASSAGE_MIN_S = 8, TARGET_S = 20, MAX_S = 40;
  SPOKEN_PASSAGE_MIN_GAP_S = 0.6 (gap eligible as a preferred cut)
- SPOKEN_CONTOUR_TURN_SEMITONES = 0.5 (a turn worth keeping at surface)
- Intensity (sage.4, tuned on Erin's real reading): SPOKEN_INTENSITY_
  SMOOTH_S = 0.55 median, RISE = 1.4, FALL = 0.7, MIN_GAP_S = 0.3.
  Measured there: 975 -> 306 intensity turns over 143 s.
- Transcription: faster-whisper `base`, VAD off, word timestamps on.
  `--initial-prompt` optional and OFF by default; on the real excerpt
  it fixed one proper noun and dropped words elsewhere (345 -> 330
  accepted), so priming is a recorded choice, never a silent default.
- Non-WAV input decodes via PyAV (bundled with faster-whisper) when
  ffmpeg is absent; no manual conversion step.
These are estimates with reasons, revisable on evidence (esp. the
two-readings experiment), never silent edits (changelog discipline).

## Validation so far (local, no audio committed)

- Synthetic: pitch plateaus/glide, pause placement, amplitude control,
  crossing-word and crossing-pause no-leak, silence contradiction,
  short-word silence, intensity A/B distinction (tests/test_spoken_word.py).
- Tamsin's independent suites against this code: 12/12 and 9/9.
- Real single reading (Erin, Pride and Prejudice excerpt, 143 s,
  private): transcription completed, 347 accepted words, 43 pauses,
  7 passages, median pitch ~185 Hz. Whisper errors are ordinary
  mishearings (e.g. Michaelmas -> "Michael Miss"), flagged locally.
- Still outstanding: the two-readings experiment with deliberate
  differences withheld from the extractor, on real speech.

## Word release and qualification (Tamsin review, 1.5 fix pass)

- Release by estimated completion: a word appears in the first passage
  whose end >= its estimated end; original start is preserved, and the
  visible text is built from released words only.
- ASR candidates are retained separately (word_candidates, each with a
  status); accepted/uncertain words form the listening text. A word over
  exact digital silence is contradiction_silence: flagged, kept as
  evidence, never delivered as text. Low probability and no-activity are
  local uncertainties, visible on the word itself. Pitch absence alone
  never rejects (unvoiced consonants are real speech).
- Transcription status/reason travels with every spoken passage; "no
  transcript was produced" must never read as "Erin said nothing."
  Status is a typed state (disabled/unavailable/failed/completed),
  separate from word yield. Diagnostics are passage-local: runtime
  state now, content-bearing flags/counts only for released audio;
  whole-recording status lives in the summary (Tamsin v2 #1/#4).
- Default listening view is compact: released words, contour turns,
  intensity turns (ratio-based, unvoiced material included), voiced
  runs (breaks preserved, ends clipped to passage/recording), observed
  pauses, mean RMS, local status. Full frame arrays remain in the
  canonical record only.
- Short final passage is a documented exception to the grouping
  minimum: the minimum is a preference for selected cuts, not a
  guarantee for a final tail (41 s may deliver 40 + 1).

## Privacy (Erin's boundary)

Recordings and derived artefacts must stay outside any public
repository. Controls, described accurately (not as absolutes):
.gitignore rules for audio formats, *_sensory_object.json,
*_spoken_word.png, .mme-listening/, out/, transcripts/manuscripts/
private folders; private data kept outside the repo tree in the first
place; and the Git index checked before any commit, because ignore
rules do not untrack already-tracked files. Code and spec only leave
this PC when Erin says so.
