# Sage build notes — 1.3.0-sage.1

This is the third grounded expansion of the Sage experimental MME branch. It
keeps the 1.1 sensory channels and the 1.2 pitch/pulse channels, and adds one
ability that materially affects how a listener can experience musical form:
recognizing when material comes back.

## New in this pass (1.3)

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
