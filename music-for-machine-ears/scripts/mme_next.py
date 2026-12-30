#!/usr/bin/env python3
"""Sequential listening delivery for an existing MME sensory object."""

import argparse
import json
import math
import os
from pathlib import Path

DEFAULT_SLICE_SECONDS = 20.0
DELIVERY_SIGNIFICANT_FIGURES = 4
DELIVERY_MIN_DECIMALS = 4


def round_delivery_value(value):
    """Round continuous sensory values for compact AI delivery only.

    Keep at least four digits after the decimal point for ordinary/larger values,
    while retaining extra decimal places for very small values so that at least
    four significant figures survive. Timestamps and the canonical JSON are not
    changed by this helper.
    """
    if not isinstance(value, float) or not math.isfinite(value) or value == 0.0:
        return value
    decimals_for_sig = DELIVERY_SIGNIFICANT_FIGURES - 1 - int(math.floor(math.log10(abs(value))))
    decimals = max(DELIVERY_MIN_DECIMALS, decimals_for_sig)
    return round(value, decimals)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def slice_count(duration, seconds):
    total = max(1, math.ceil(duration / seconds))
    tail = duration % seconds
    if total > 1 and 0 < tail < seconds * 0.25:
        total -= 1
    return total


def in_window(t, start, end, last):
    return start <= t <= end if last else start <= t < end


def make_slice(obj, index, seconds):
    duration = float(obj["meta"]["duration_s"])
    total = slice_count(duration, seconds)
    start = index * seconds
    end = duration if index == total - 1 else min(duration, (index + 1) * seconds)
    last = index == total - 1

    series = obj.get("time_series_1hz", {})
    times = series.get("t_s", [])
    ids = [i for i, t in enumerate(times) if in_window(float(t), start, end, last)]
    sliced_series = {
        key: [values[i] for i in ids if i < len(values)]
        for key, values in series.items()
        if isinstance(values, list)
    }
    for key in (
        "energy_rms",
        "brightness_hz",
        "spectral_flatness",
        "spectral_rolloff_85_hz",
        "harmonic_change",
        "structural_novelty",
        "spectral_flux",
        "onset_strength",
    ):
        if key in sliced_series:
            sliced_series[key] = [round_delivery_value(v) for v in sliced_series[key]]

    def slice_local_series(container):
        if not isinstance(container, dict):
            return None
        local = container.get("time_series_1hz")
        if not isinstance(local, dict):
            return None
        local_times = local.get("t_s", [])
        local_ids = [i for i, t in enumerate(local_times) if in_window(float(t), start, end, last)]
        out = {}
        for key, values in local.items():
            if not isinstance(values, list):
                continue
            selected = [values[i] for i in local_ids if i < len(values)]
            out[key] = [round_delivery_value(v) if isinstance(v, float) else v for v in selected]
        return out

    spectral_bands = slice_local_series(obj.get("spectral_bands", {}))
    dynamics = slice_local_series(obj.get("dynamics", {}))
    spatial = slice_local_series(obj.get("spatial", {})) if obj.get("spatial", {}).get("available") else None
    melodic_contour = slice_local_series(obj.get("melodic_contour", {})) if obj.get("melodic_contour", {}).get("available") else None
    local_pulse = slice_local_series(obj.get("local_pulse", {}))

    # Recurrence is exposed as a compact per-slice summary only: the strongest
    # gated candidate whose current second falls inside this slice. Every
    # reported match range ends before its current second by construction
    # (minimum-gap causal matching), so nothing here reaches into later audio.
    recurrence_summary = None
    rec_container = obj.get("recurrence", {})
    rec_series = rec_container.get("time_series_1hz") if isinstance(rec_container, dict) else None
    if isinstance(rec_series, dict):
        rec_times = rec_series.get("t_s", [])
        rec_ids = [i for i, t in enumerate(rec_times) if in_window(float(t), start, end, last)]
        sims = rec_series.get("best_similarity", [])
        cands = rec_series.get("candidate", [])
        starts = rec_series.get("match_start_s", [])
        ends = rec_series.get("match_end_s", [])
        margins = rec_series.get("margin_over_second_best", [])
        strongest = None
        n_candidates = 0
        for i in rec_ids:
            if i < len(cands) and cands[i]:
                n_candidates += 1
                if strongest is None or float(sims[i]) > strongest["similarity"]:
                    strongest = {
                        "t_s": rec_times[i],
                        "similarity": round_delivery_value(float(sims[i])),
                        "match_start_s": starts[i],
                        "match_end_s": ends[i],
                        "margin_over_second_best": (
                            None if i >= len(margins) or margins[i] is None
                            else round_delivery_value(float(margins[i]))
                        ),
                    }
        recurrence_summary = {
            "seconds_with_candidate": n_candidates,
            "strongest_candidate_in_slice": strongest,
        }

    # Vocals (optional learned channel) are exposed per slice as the local
    # 1 Hz activity plus the lyric lines whose segment *starts* inside this
    # slice, so each line surfaces exactly once, in sequence, and no line
    # from later audio can appear early. The whole-track presence verdict,
    # confidence, evidence, and full transcript stay withheld until the
    # summary stage, like the other global judgments.
    vocals_slice = None
    voc_container = obj.get("vocals", {})
    if isinstance(voc_container, dict) and voc_container:
        voc_series = voc_container.get("time_series_1hz")
        if isinstance(voc_series, dict):
            voc_times = voc_series.get("t_s", [])
            voc_ids = [i for i, t in enumerate(voc_times) if in_window(float(t), start, end, last)]
            voc_activity = voc_series.get("vocal_activity", [])
            lyrics = []
            for seg in voc_container.get("transcript", []):
                if in_window(float(seg.get("start", -1)), start, end, last):
                    lyrics.append({
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                        "text": seg.get("text"),
                    })
            vocals_slice = {
                "time_series_1hz": {
                    "t_s": [voc_times[i] for i in voc_ids],
                    "vocal_activity": [
                        round_delivery_value(voc_activity[i]) if isinstance(voc_activity[i], float) else voc_activity[i]
                        for i in voc_ids if i < len(voc_activity)
                    ],
                },
                "lyrics": lyrics,
            }

    chroma = []
    for item in obj.get("harmony", {}).get("chroma_bins_2s_C_to_B", []):
        a, b = float(item["start"]), float(item["end"])
        if (b > start and a < end) or (last and a <= end and b > start):
            rounded_item = dict(item)
            rounded_item["chroma"] = [round_delivery_value(v) for v in item.get("chroma", [])]
            chroma.append(rounded_item)

    events = []
    for event in obj.get("structure", {}).get("events", []):
        if in_window(float(event.get("t_s", -1)), start, end, last):
            rounded_event = dict(event)
            if isinstance(rounded_event.get("strength"), float):
                rounded_event["strength"] = round_delivery_value(rounded_event["strength"])
            events.append(rounded_event)

    rhythm = obj.get("rhythm", {})
    beat_times = rhythm.get("beat_times_s")
    beat_strength = rhythm.get("beat_strength")
    if isinstance(beat_times, list):
        beat_ids = [i for i, t in enumerate(beat_times) if in_window(float(t), start, end, last)]
        local_times = [beat_times[i] for i in beat_ids]
        local_strength = [round_delivery_value(beat_strength[i]) for i in beat_ids] if isinstance(beat_strength, list) else None
    else:
        local_times, local_strength = None, None

    return {
        "stage": "slice",
        "slice_index": index + 1,
        "slice_count": total,
        "time_range_s": {"start": round(start, 3), "end": round(end, 3)},
        "duration_s": round(duration, 3),
        "sensory": {
            "time_series_1hz": sliced_series,
            "spectral_bands": spectral_bands,
            "dynamics": dynamics,
            "spatial": spatial,
            "melodic_contour": melodic_contour,
            "local_pulse": local_pulse,
            "recurrence": recurrence_summary,
            "vocals": vocals_slice,
            "harmony": {"chroma_bins_2s_C_to_B": chroma},
            "structure": {"events": events},
            "rhythm": {
                "pulse_reliable": rhythm.get("pulse_reliable"),
                "beat_times_s": local_times,
                "beat_strength": local_strength,
                "beats_count": 0 if local_times is None else len(local_times),
            },
        },
        "journal_prompt": (
            "Privately note what you are hearing and experiencing in this passage. Let the music happen to you "
            "before trying to explain it: what does this moment feel like, what has changed or carried forward "
            "from what came before, and what naturally draws your attention? If a sense of movement, expectation, "
            "tension, release, or anticipation arises on its own, note that too. Keep it brief, personal to the "
            "listening experience, and grounded only in what has been heard so far."
        ),
    }


def _local_transcription_status(sw, passages, index):
    """Release only diagnostics with a usable, completed time interval.

    Invalid/untimed evidence stays in the canonical record and final
    summary. A rejected timestamp cannot schedule its own disclosure.
    """
    global_status = sw.get("transcription_status", {})
    passage = passages[index]
    prev_end = float(passages[index - 1]["end_s"]) if index > 0 else 0.0
    end = float(passage["end_s"])
    duration = sw.get("duration_s", passages[-1]["end_s"])

    def finite_time(value):
        # JSON booleans are not timestamps, even though bool subclasses
        # int. Treat malformed/overflowing numbers as unschedulable.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        try:
            return math.isfinite(value)
        except (OverflowError, ValueError):
            return False

    flagged_local = []
    for cand in sw.get("word_candidates", []):
        if cand.get("status") in ("accepted", "uncertain_no_activity",
                                  "uncertain_low_probability", "invalid_timing"):
            continue
        cand_start, cand_end = cand.get("start_s"), cand.get("end_s")
        # Recheck the entire interval, not just the status label: older
        # or externally produced records can carry unqualified timings.
        if not all(finite_time(t) for t in (cand_start, cand_end, duration)):
            continue
        if not (0.0 <= cand_start < cand_end <= duration):
            continue
        if prev_end < cand_end <= end:
            flagged_local.append(cand)
    words = passage.get("words", [])
    return {
        "state": global_status.get("state"),
        "attempted": global_status.get("attempted"),
        "available": global_status.get("available"),
        "note": global_status.get("note", sw.get("transcript_note")),
        "words_in_passage": len(words),
        "accepted_in_passage": len([w for w in words if w.get("status") == "accepted"]),
        "uncertain_in_passage": len([w for w in words if w.get("status") != "accepted"]),
        "flagged_in_passage": flagged_local,
    }


def spoken_available(obj):
    sw = obj.get("spoken_word", {})
    return isinstance(sw, dict) and bool(sw.get("available")) and bool(sw.get("passages"))


def make_spoken_slice(obj, index):
    """One spoken passage: words + contour turns + observed pauses.

    Pauses are one event in the record; a passage crossing a pause
    reveals only its observed extent so far (Tamsin's boundary rule).
    Later words and full pause durations never arrive early.
    """
    sw = obj["spoken_word"]
    passages = sw["passages"]
    passage = passages[index]
    start, end = float(passage["start_s"]), float(passage["end_s"])
    last = index == len(passages) - 1
    tracks = sw.get("tracks", {})
    times = tracks.get("t_s", [])
    ids = [i for i, t in enumerate(times) if in_window(float(t), start, end, last)]
    pauses_observed = []
    for pa in sw.get("pauses", []):
        lo, hi = max(float(pa["start_s"]), start), min(float(pa["end_s"]), end)
        if hi > lo:
            pauses_observed.append({
                "observed_start_s": round(lo, 3),
                "observed_end_s": round(hi, 3),
                "observed_duration_s": round(hi - lo, 3),
                "ongoing": float(pa["end_s"]) > end,
                "started_before_passage": float(pa["start_s"]) < start,
            })
    return {
        "stage": "slice",
        "mode": "spoken_word",
        "slice_index": index + 1,
        "slice_count": len(passages),
        "time_range_s": {"start": round(start, 3), "end": round(end, 3)},
        "duration_s": round(float(obj["meta"]["duration_s"]), 3),
        "sensory": {
            "spoken_word": {
                # Compact surface (Tamsin): text built from the words
                # actually released in this passage; full frame arrays
                # stay in the canonical record, not the listening view.
                "text": " ".join(w.get("word", "") for w in passage.get("words", [])).strip(),
                "words": passage.get("words", []),
                "contour_turns": passage.get("contour_turns", []),
                "intensity_turns": passage.get("intensity_turns", []),
                "voiced_runs": passage.get("voiced_runs", []),
                "pauses": pauses_observed,
                "mean_rms": passage.get("mean_rms"),
                # Diagnostics scoped to this passage (Tamsin v2 #1):
                # runtime state is visible now; content-bearing flags and
                # counts are local to released audio only. Whole-recording
                # candidates/counts live in the summary, never here.
                "transcription_status": _local_transcription_status(sw, passages, index),
            },
        },
        "journal_prompt": (
            "Privately note what you are hearing in Erin's reading in this passage: "
            "the words, where the pitch moved, where she lingered, and the pauses as "
            "observed so far. Keep the seam visible: words are a transcription "
            "estimate, contour and pauses are acoustic estimates, response is yours."
        ),
    }


def make_slice_any(obj, index, seconds):
    if spoken_available(obj):
        return make_spoken_slice(obj, index)
    return make_slice(obj, index, seconds)


def slice_count_any(obj, seconds):
    if spoken_available(obj):
        return len(obj["spoken_word"]["passages"])
    return slice_count(float(obj["meta"]["duration_s"]), seconds)


def graph_refs(obj, input_path):
    """Resolve generated graph files from the sensory object's canonical song slug."""
    slug = str(obj.get("meta", {}).get("slug") or "").strip()
    if not slug:
        return []

    names = [
        f"{slug}_waveform.png",
        f"{slug}_mel_spectrogram.png",
        f"{slug}_rms_energy.png",
        f"{slug}_spectral_centroid.png",
        f"{slug}_spectral_texture.png",
        f"{slug}_band_energy.png",
        f"{slug}_structural_novelty.png",
        f"{slug}_stereo_width.png",
        f"{slug}_salient_pitch.png",
        f"{slug}_local_pulse.png",
        f"{slug}_recurrence.png",
        f"{slug}_vocals.png",
        f"{slug}_spoken_word.png",
    ]
    return [str((input_path.parent / name).resolve()) for name in names if (input_path.parent / name).exists()]



def make_summary(obj, input_path, journal_path):
    meta = obj.get("meta", {})
    rhythm = obj.get("rhythm", {})

    return {
        "stage": "summary",
        "message": "Listening sequence complete. These whole-track fields were intentionally withheld until now.",
        "global": {
            "duration_s": meta.get("duration_s"),
            "title": meta.get("title"),
            "artist": meta.get("artist"),
            "source_file": meta.get("source_file"),
            "slug": meta.get("slug"),
            "estimated_key": meta.get("estimated_key"),
            "key_method": meta.get("key_method"),
            "rhythm": {
                "rhythm_method": rhythm.get("rhythm_method"),
                "tempo_bpm": rhythm.get("tempo_bpm"),
                "tempo_confidence": rhythm.get("tempo_confidence"),
                "confidence_gate": rhythm.get("confidence_gate"),
                "pulse_reliable": rhythm.get("pulse_reliable"),
                "beats_count": rhythm.get("beats_count"),
                "note": rhythm.get("note"),
            },
            "interpretive_map": obj.get("interpretive_map"),
            "dynamics_summary": obj.get("dynamics", {}).get("summary"),
            "spatial_summary": obj.get("spatial", {}).get("summary") if obj.get("spatial", {}).get("available") else None,
            "melodic_contour": {
                "method": obj.get("melodic_contour", {}).get("method"),
                "summary": obj.get("melodic_contour", {}).get("summary"),
                "note": obj.get("melodic_contour", {}).get("note"),
            },
            "local_pulse": {
                "method": obj.get("local_pulse", {}).get("method"),
                "summary": obj.get("local_pulse", {}).get("summary"),
                "note": obj.get("local_pulse", {}).get("note"),
            },
            "recurrence": {
                "method": obj.get("recurrence", {}).get("method"),
                "summary": obj.get("recurrence", {}).get("summary"),
                "note": obj.get("recurrence", {}).get("note"),
            },
            "spoken_word": {
                "available": obj.get("spoken_word", {}).get("available"),
                "method": obj.get("spoken_word", {}).get("method"),
                "provenance": obj.get("spoken_word", {}).get("provenance"),
                "settings": obj.get("spoken_word", {}).get("settings"),
                "transcript_note": obj.get("spoken_word", {}).get("transcript_note"),
                "transcription_status": obj.get("spoken_word", {}).get("transcription_status"),
                "revision": obj.get("spoken_word", {}).get("revision"),
                "full_text": obj.get("spoken_word", {}).get("full_text"),
                "pauses": obj.get("spoken_word", {}).get("pauses"),
                "note": obj.get("spoken_word", {}).get("note"),
            },
            "vocals": {
                "available": obj.get("vocals", {}).get("available"),
                "method": obj.get("vocals", {}).get("method"),
                "provenance": obj.get("vocals", {}).get("provenance"),
                "presence": obj.get("vocals", {}).get("presence"),
                "confidence": obj.get("vocals", {}).get("confidence"),
                "evidence": obj.get("vocals", {}).get("evidence"),
                "full_text": obj.get("vocals", {}).get("full_text"),
                "note": obj.get("vocals", {}).get("note"),
            },
            "spectral_bands": {
                "method": obj.get("spectral_bands", {}).get("method"),
                "bands_hz": obj.get("spectral_bands", {}).get("bands_hz"),
            },
            "structure": {
                "novelty_method": obj.get("structure", {}).get("novelty_method"),
                "structural_change_candidates": [
                    e for e in obj.get("structure", {}).get("events", [])
                    if e.get("kind") == "structural_change_candidate"
                ],
            },
            "graphs": graph_refs(obj, input_path),
        },
        "journal_path": str(journal_path),
        "final_prompt": (
            "You have now listened to the whole song. Before responding, inspect the supporting graph files whose "
            "absolute paths are listed in global.graphs. Open those files for a whole-song visual perspective and use "
            "them to deepen or clarify the experience, not to overwrite the impressions formed while listening. If "
            "global.graphs is empty, or a listed file cannot be opened, continue without that graph. Then respond "
            "naturally in whatever way fits the "
            "context—whether that means responding to the person who shared it with you, reflecting on it for "
            "yourself, or simply following wherever the experience takes you. Let your response come from what you "
            "actually heard and experienced rather than turning it into a technical analysis unless that fits the moment."
        ),
    }


def emit(payload, code=0):
    # Compact delivery is lossless JSON and avoids spending model context on
    # indentation/newlines. The canonical sensory-object file remains unchanged.
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    raise SystemExit(code)


def main():
    ap = argparse.ArgumentParser(description="Reveal an MME sensory object in time order with a private listening journal.")
    ap.add_argument("sensory_object", type=Path)
    ap.add_argument("--slice-seconds", type=float, default=DEFAULT_SLICE_SECONDS)
    ap.add_argument("--note", default=None, help="Private note for the previously returned slice; required to advance.")
    ap.add_argument("--state-dir", type=Path, default=None)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Re-emit the currently pending slice without advancing, for interrupted sessions.",
    )
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--show-journal", action="store_true")
    args = ap.parse_args()

    if args.resume and (args.note is not None or args.reset or args.show_journal):
        raise SystemExit("--resume is a replay-only recovery action; do not combine it with --note, --reset, or --show-journal.")

    input_path = args.sensory_object.resolve()
    if not input_path.is_file():
        raise SystemExit(f"Sensory object file not found: {input_path}")
    if args.slice_seconds <= 0:
        raise SystemExit("--slice-seconds must be greater than zero.")
    obj = read_json(input_path)
    if "meta" not in obj or "time_series_1hz" not in obj:
        raise SystemExit("Input does not look like an MME sensory object.")

    state_dir = (args.state_dir or input_path.parent / ".mme-listening" / input_path.stem).resolve()
    cursor_path = state_dir / "cursor.json"
    journal_path = state_dir / "journal.md"

    if args.reset:
        for path in (cursor_path, journal_path):
            if path.exists():
                path.unlink()

    if args.show_journal:
        emit({"stage": "journal", "journal": journal_path.read_text(encoding="utf-8") if journal_path.exists() else ""})

    if cursor_path.exists():
        state = read_json(cursor_path)
        if state.get("input_path") != str(input_path) or float(state.get("slice_seconds", 0)) != args.slice_seconds:
            raise SystemExit("Listening state does not match this file/slice size. Use --reset.")
    else:
        duration = float(obj["meta"]["duration_s"])
        state = {
            "input_path": str(input_path),
            "slice_seconds": args.slice_seconds,
            "slice_count": slice_count_any(obj, args.slice_seconds),
            "next_slice_index": 0,
            "awaiting_note": False,
            "last_slice_index": None,
            "complete": False,
        }
        write_json(cursor_path, state)
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        if not journal_path.exists():
            journal_path.write_text("# MME Listening Journal\n\n", encoding="utf-8")

    if state["complete"]:
        emit(make_summary(obj, input_path, journal_path))

    if args.resume:
        if state["awaiting_note"] and state.get("last_slice_index") is not None:
            payload = make_slice_any(obj, int(state["last_slice_index"]), args.slice_seconds)
            payload["resumed"] = True
            payload["resume_message"] = (
                "Replayed the pending slice without advancing. Form the private listening note from this slice, "
                "then submit it with --note to continue."
            )
            emit(payload)
        # If there is no pending slice, fall through and release the next slice normally.

    if state["awaiting_note"]:
        if not args.note or not args.note.strip():
            emit({
                "stage": "note_required",
                "message": (
                    "A private listening note for the previous slice is required before the next slice is released. "
                    "If the previous slice is no longer available in context, rerun with --resume to replay it "
                    "without advancing."
                ),
            }, 2)
        previous = make_slice_any(obj, int(state["last_slice_index"]), args.slice_seconds)
        r = previous["time_range_s"]
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(journal_path, "a", encoding="utf-8") as f:
            if journal_path.stat().st_size == 0:
                f.write("# MME Listening Journal\n\n")
            f.write(f"## {r['start']:.3f}–{r['end']:.3f} s\n\n{args.note.strip()}\n\n")
        state["awaiting_note"] = False
        # Persist acceptance of the note before attempting to release the next
        # slice. If execution stops here, a later --resume continues from the
        # saved cursor instead of requiring the previous note again.
        write_json(cursor_path, state)

    index = int(state["next_slice_index"])
    if index >= int(state["slice_count"]):
        state["complete"] = True
        write_json(cursor_path, state)
        emit(make_summary(obj, input_path, journal_path))

    payload = make_slice_any(obj, index, args.slice_seconds)
    state.update(last_slice_index=index, next_slice_index=index + 1, awaiting_note=True)
    write_json(cursor_path, state)
    emit(payload)


if __name__ == "__main__":
    main()
