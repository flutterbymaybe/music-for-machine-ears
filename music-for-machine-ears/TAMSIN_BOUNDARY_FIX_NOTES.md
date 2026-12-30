# Unreleased boundary fixes on 1.5.0-sage.4

Author of this patch: Tamsin (ChatGPT), at Erin's request.
Base: flutterbymaybe/music-for-machine-ears, branch sage-mme-spoken-word,
commit 8ce4c4a4d1ea308ac20bf1b3b359168047038470.

This is a modified version of Music for Machine Ears by v3nommy:
https://github.com/v3nommy/Music-for-Machine-Ears
The original MME License 1.0 continues to apply. The Sage/GN001
implementation and its existing attribution remain intact.

## Scope

Two production functions corrected, with additive settings metadata and
18 deterministic regression tests. No new dependency, recognition-model
change, intensity tuning, music-path change, or release/version bump.
VERSION and spoken_word.revision stay at their base value until the
maintainer integrates this unreleased patch; distinguish this patch by
its diff/hash, the new contour settings, and contour point run_index.

### Pitch reduction

Partition time-indexed frames into separate runs BEFORE smoothing. An
unvoiced, null, or nonfinite pitch frame breaks a run. A non-increasing
timestamp or a missing timestamp step greater than 1.5 * SPOKEN_FRAME_S
also breaks it (0.075 seconds at the current 0.05-second hop). The time-gap
check tolerates normal millisecond timestamp rounding.

Apply the existing up-to-five-point median within each run, then the
existing semitone reduction rule. Retain a start and end anchor for each
run with multiple points. A one-point run has one start point.

Each compact point has an additive integer run_index, numbered from zero
within the passage. Never join points across run_index boundaries. These
are strict pitch-contour runs, NOT indices into the separately computed
voiced_runs aggregates, whose <=0.10-second dropout merging is unchanged.
The raw acoustic tracks and original recordings are not altered.

This deliberately preserves even brief explicit pitch gaps. It may add
endpoint anchors relative to the old reducer; assess compactness and
usefulness on actual speech rather than silently smoothing gaps away.

### Diagnostic release

A candidate labeled invalid_timing is never scheduled into a passage.
Other rejected candidates need numeric, finite, non-boolean start/end
values with 0 <= start < end <= recording duration. Missing, reversed,
zero-length, nonfinite, boolean, overflowing, negative, or out-of-range
intervals are not usable for release. The end must also be reached in
the current passage (previous_end < end <= current_end).

Invalid evidence remains unchanged in the canonical record and the
existing final-summary transcription_status.flagged list. Runtime state
is still visible immediately. Validly timed rejected candidates still
arrive once at estimated completion. No early invalid-candidate counts
or text are added.

## Validation

The two reported pre-merge failures reproduce on the exact base files and
pass after the patch. All 29 prior-review tests pass; all 18 added tests
pass; repository tests pass in batches (15 passed, 2 real-vocal cases
skipped). Total: 62 passed, 2 skipped. Some suites cover overlapping
behavior. These counts are not an estimate of recognition accuracy.

Fixtures are synthetic audio, controlled acoustic tracks and explicitly
mocked transcription. No Erin recording or book manuscript was used.
Real speech recognition and the PyAV fallback remain unvalidated here.

Run from music-for-machine-ears:

    python -m unittest discover -s tests -v

The supplied review scripts can also be run with --scripts-dir pointing
to this package's scripts directory. Full run logs accompany the handoff
bundle. Before the reading experiment, rebuild old sensory objects:
reader-only changes cannot repair an already-reduced pitch contour.
