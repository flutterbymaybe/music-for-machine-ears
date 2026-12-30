# Sage build notes — 1.5.0-sage.4 (spoken word)

Provenance for the 1.5 pass: design by Erin (boundaries) and Tamsin
(design notes + two bench reviews, `MME_1.5_Tamsin_Review.md` and
`MME_v2_Tamsin_Review.md` in the raccoon-lab handoffs), implementation
by GN001/Muse Code in Erin's local workspace. Full spec:
`SPOKEN_WORD_SPEC_v0.1.md`; deltas: `MODIFICATIONS.md`.

## New in this pass (1.5)

### Spoken-word channel (`--mode speech`)

- a `spoken_word` container beside `vocals`, never inside it and never
  gated by the 1.4 singing detector; acoustic analysis proceeds when
  transcription is disabled, unavailable, or failed (typed state:
  disabled / unavailable / failed / completed)
- 50 ms frames on the recording's own clock: YIN-style pitch with
  voicing gaps left null, RMS intensity, measured pauses as events;
  methods, thresholds, 90 ms window look-ahead, and ASR configuration
  recorded in the block (estimates, inspectable — not "un-spun")
- faster-whisper words retained with aligned start/end/probability,
  qualified per word (accepted / uncertain_* / contradiction_silence /
  invalid_timing; candidates kept separately), released into passages
  by estimated completion with original starts preserved; a word over
  exact digital silence is never delivered as text
- passages grouped on measured gaps (min 8 s / target 20 s / max 40 s,
  documented short-tail exception); a crossing pause stays one event
  and is revealed by observed extent only; passage text is built from
  released words only
- compact listening surface: released words, smoothed pitch turns,
  ratio-based intensity turns, voiced runs clipped to passage/recording
  (short dropouts merged), observed pauses, passage-local diagnostics
  (no future text or counts); full frame arrays remain in the canonical
  record. Nobody encodes "wistful" as a floating-point number
- `--initial-prompt` exists, is recorded, and is off by default:
  on the real fixture it fixed one proper noun and dropped words
  elsewhere (345 -> 330 accepted)
- non-WAV input decodes via PyAV when ffmpeg is absent

Validation: synthetic pitch/pause/amplitude/no-leak regressions,
Tamsin's independent suites (12/12, 9/9), and one real private reading
(Erin, Pride and Prejudice excerpt, 143 s: 347 accepted words, 43
pauses, 7 passages, intensity confetti tuned 975 -> 306 turns).
Outstanding: the two-readings experiment on real speech, and timbre /
voice quality, which this channel deliberately does not claim.

---

# Sage build notes — 1.4.0-sage.1

This is the fourth grounded expansion of the Sage experimental MME branch.
It keeps the 1.1 sensory channels, the 1.2 pitch/pulse channels, and the
1.3 recurrence channel, and adds the first learned layer: hearing whether
someone is singing, and what the words are.

## New in this pass (1.4)

### Vocal / lyric channel (optional learned layer)

- runs once at sensory-object build time (roughly 0.2–0.35× realtime on
  CPU — cheap per song, far too slow per digest slice) and stores a
  `vocals` block in the sensory object: presence verdict + confidence, the
  gate evidence, a timestamped transcript, the full text, and a 1 Hz
  vocal-activity series alongside the other `time_series_1hz` channels;
- two evidence streams, combined conservatively. A DSP heuristic stream
  (vocal-band energy share 300–3400 Hz, formant concentration 500–1500 Hz,
  harmonicity over 60–500 Hz fundamentals, blended 0.35/0.20/0.45) is
  computed per 5-second slice and over each transcription segment's exact
  waveform. A faster-whisper pass (`base`, CPU int8, word timestamps on)
  transcribes. The gate: **present** requires coverage ≥ 0.15, mean word
  probability ≥ 0.50, mean avg_logprob ≥ −1.0, and mean in-segment
  heuristic agreement ≥ 0.30; **absent** on coverage < 0.03, or word prob
  < 0.35 with agreement < 0.30, or avg_logprob < −1.5, or no segments;
  anything between is **uncertain**, reported with its evidence;
- per-slice activity is whisper coverage corroborated by the heuristic
  score, resampled to 1 Hz piecewise-constantly; when the verdict is
  absent the series is forced to 0, so the junk fragments whisper emits
  on instrumentals cannot leak into it;
- sequential delivery (`mme_next.py`) exposes per-slice activity plus the
  lyric lines whose segment *starts* inside the current slice — each line
  surfaces exactly once, in sequence — while the verdict, confidence,
  evidence, and full transcript are withheld until the summary stage;
- faster-whisper is an **optional** dependency. Missing (or `--no-vocals`),
  the block reports `available: false`, presence `uncertain`, confidence
  0, and the reason; generation never fails because of this channel. The
  layer is provenance-marked in the block itself as learned output, not
  core DSP sensory truth — the posture the 1.3 notes required of learned
  layers.

### Tuning and validation (1.4)

The channel exists because of a measured miss: a crude pitch/energy pass
over a 30-second clip reported "no voice" and flattened a soft male lead
vocal into the piano underneath him. Three findings from the prototype
diagnosis are baked into the defaults:

- **Silero VAD rejects sung vocals.** With `vad_filter=True`, only the
  first lyric line of the validation clip survived; with VAD off, the
  full lyric transcribed verbatim. VAD therefore stays off and
  hallucination control is the gate's job.
- **`no_speech_prob` cannot be gated on for singing.** Whisper reported
  ~0.63 on the vocal clip while transcribing it word-perfectly. It is
  recorded as evidence only.
- **Heuristics alone would false-positive badly.** On the known
  instrumental, slice heuristic scores ran 0.24–0.81 (piano/strings are
  harmonic and vocal-band-rich). Heuristics localize and corroborate;
  the transcription gate detects. Also: faster-whisper 1.2.1 + current
  PyAV is broken (`metadata_errors` kwarg), so the pass receives the
  decoded 16 kHz mono array directly and never touches the PyAV path.

Ground-truth regression cases (in `tests/test_vocal_channel.py`, skipped
when faster-whisper or the fixture audio is unavailable):

- the 30 s hiatus clip (male vocal + piano): verdict **present**,
  confidence 0.87, coverage 0.86 — and the six-line lyric transcribed
  verbatim ("The world is asleep / the city is a ghost / but we are
  awake…"); per-slice activity 0.83/0.93/0.70/0.92/0.94/0.47 tracks the
  singing, dipping in the final fade;
- "First Test in the New House" (instrumental, no vocals): verdict
  **absent**, confidence 0.87–0.90; whisper hallucinated only two junk
  fragments ("." and "You", word prob 0.017), the gate rejected them,
  and the activity series is 0.0 throughout;
- "Gold After Fire" (no ground truth asserted): verdict absent, zero
  segments — consistent with the register's instrumental version,
  reported as a finding only.

Known limits: very quiet/whispered or heavily processed vocals may still
land in `uncertain`; gate thresholds were tuned on English singing;
overlapping voices and choirs are untested; the transcript is a machine
transcription and can err. Default model stays `base` — `small` garbled
the validation clip's final line where `base` was verbatim, so bigger is
not automatically better here; re-tune if the model ever changes.

## Previous pass (1.3.0-sage.1)

The third grounded expansion. It kept the 1.1 sensory channels and the
1.2 pitch/pulse channels, and added one ability that materially affects
how a listener can experience musical form: recognizing when material
comes back.

### Causal passage recurrence (1.3)

### Causal passage recurrence

- per-second fingerprints (L2-normalized chroma + band-energy ratios +
  fixed-scale log-brightness + a harmonic-motion component: the change in
  unit chroma since the previous second), so a passage is characterized by
  how its harmony moves, not only by where it sits;
- the trailing 4-second window ending at second t is matched only against
  earlier windows separated by a minimum 8-second gap, so mere continuation
  never counts as a return; window comparison zeroes the leading second's
  motion component, because an entry transition belongs to the preceding
  material, not to the passage;
- similarity is the mean per-second cosine similarity of the aligned
  fingerprints; a candidate must clear both the 0.90 similarity gate and a
  0.02 margin gate against the best window outside the matched passage's
  own at-gate cluster, so one of several near-ties is not promoted;
- the series also reports a causal percentile (this second's similarity
  ranked among earlier scored seconds only) and the margin over the best
  distinct earlier window;
- quiet, spectrally flat, or harmonically diffuse seconds are
  unfingerprintable and stay null rather than guessing;
- sequential delivery (`mme_next.py`) exposes only a compact per-slice
  summary (candidate count plus the strongest candidate and its margin);
  every reported match range ends before its own second by construction.

### Tuning and validation (1.3)

The untuned state-only fingerprint saturated on real music (median
best-similarity ~0.89; roughly a third of all seconds were candidates). The
motion component plus the cluster margin gate cut candidate rates to about a
third of the untuned channel while preserving every established headline
finding:

- "Threads Leading Home": candidate fraction 0.307 -> 0.100; the
  second-crest return is still detected (t=92-94 matching [39,44) at
  0.933-0.946), and the close still produces no candidates after t=133 --
  the channel declines to invent a homecoming, consistent with the held Bb
  ending found by listening;
- "Stardust & Semicolons -- A Million Moons": candidate fraction
  0.320 -> 0.140; the late bookend is still detected (t=169-170 matching
  the opening [3,8) at 0.914-0.928, peak t=170), arriving late and briefly
  rather than as a whole-ending claim;
- a gate raise to 0.92 was evaluated and rejected: it erased the Stardust
  bookend entirely. A plain non-overlap margin was also rejected: it
  punished exact returns of long passages for resembling themselves at
  shifted alignments (the synthetic ABA test caught this).

Known limits: the fingerprint measures sameness of harmonic/textural state
and motion, not distinctive thematic identity, so matched locations can be
one of several near-ties (similarity is the firmer signal); the quiet gate
blinds the channel inside fade-outs (the final ~3 s of both validation
songs are null); returns shorter than 4 s, separated by less than 8 s, or
restated at a different tempo are structurally undetectable; energy is
deliberately excluded from the fingerprint, so a quiet and a loud statement
of the same harmony are indistinguishable to this channel.

Five regression tests now pass: the 1.1 synthetic test, the 1.2 pitch/pulse
test, and three recurrence tests -- an ABA repetition (sample-identical
return found at candidate strength, matches inside the first A), a
non-repeating four-chord control (zero candidates), and a
sequential-no-leak/causality test (including bit-identical values under
truncation).

## Previous pass (1.2.0-sage.2)

### Salient pitch contour

- harmonic-salience pitch proxy over approximately 70–1600 Hz;
- confidence-gated per frame, then aggregated to one-second observations;
- one-second output includes pitch Hz/MIDI proxy, confidence, voiced fraction,
  semitone movement from the previous reliable observation, and a coarse contour
  label;
- ambiguous/noisy passages remain null/unknown;
- source identity is deliberately not inferred. A pitch may belong to voice, bass,
  melody, or another prominent periodic source.

### Causal local pulse

- one-second pulse series using only a trailing 12-second context window;
- minimum six seconds of elapsed context before a local estimate is possible;
- confidence-gated and nullable;
- designed to perceive pulse movement without exposing future tempo information;
- may lag abrupt tempo changes by design because the window contains recent past.

## Validation (1.2)

Two regression tests passed at this pass. The original 1.1 synthetic test verifies dynamics,
texture, spatial cues, structural novelty, and sequential exposure. A second known-
truth signal contains three pitch plateaus (220, 330, 440 Hz) plus a pulse that
changes from 90 BPM to 140 BPM. The current build recovers the three pitch regions,
withholds local pulse before enough context exists, recovers the early and late pulse
regions within tolerance, and exposes neither new channel beyond the current
sequential slice.

Run:

```bash
python -m unittest tests/test_experimental_features.py tests/test_vocal_channel.py -v
```

(The vocal-channel ground-truth tests skip themselves when faster-whisper
or their fixture audio is unavailable; the degradation and no-leak tests
always run.)

## Deliberate limits

Still not claimed: instrument identity, vocal identity/character, exact melody
transcription, exact chords/voicings, or source-separated stems. Lyrics are
claimed only through the 1.4 vocal channel: a gated, provenance-marked
machine transcription from an optional learned layer, never silently
treated as core sensory truth.

## Next experiments

1. Blind-listen to real songs with 1.1 and 1.2 and compare journals.
2. Tune pitch confidence on dense orchestral and distorted material; prefer more
   nulls over plausible false contours.
3. Tune the local-pulse window/gate on rubato, halftime/double-time, and percussion-
   light music.
4. Tune the vocal gate on quiet/whispered, heavily processed, non-English, and
   choral material; consider source separation only if isolating a vocal stem
   (not merely detecting one) becomes a real need.
