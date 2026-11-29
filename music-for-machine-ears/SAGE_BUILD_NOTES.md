# Sage build notes — 1.2.0-sage.2

This is the second grounded expansion of the Sage experimental MME branch. It
keeps the 1.1 sensory channels and adds two abilities that materially affect how a
listener can experience musical motion without claiming human-style hearing.

## New in this pass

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

## Validation

Two regression tests now pass. The original 1.1 synthetic test verifies dynamics,
texture, spatial cues, structural novelty, and sequential exposure. A second known-
truth signal contains three pitch plateaus (220, 330, 440 Hz) plus a pulse that
changes from 90 BPM to 140 BPM. The current build recovers the three pitch regions,
withholds local pulse before enough context exists, recovers the early and late pulse
regions within tolerance, and exposes neither new channel beyond the current
sequential slice.

Run:

```bash
python -m unittest tests/test_experimental_features.py -v
```

## Deliberate limits

Still not claimed: instrument identity, vocal identity/character, exact melody
transcription, exact chords/voicings, lyrics, or source-separated stems. Learned
layers such as speech transcription or source separation should remain optional and
provenance-marked rather than silently becoming core sensory truth.

## Next experiments

1. Blind-listen to real songs with 1.1 and 1.2 and compare journals.
2. Tune pitch confidence on dense orchestral and distorted material; prefer more
   nulls over plausible false contours.
3. Tune the local-pulse window/gate on rubato, halftime/double-time, and percussion-
   light music.
4. Only after those tests, consider a confidence-gated harmonic-movement layer or
   optional source-separated listening.
