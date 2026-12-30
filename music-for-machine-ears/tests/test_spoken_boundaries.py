"""Boundary regressions for the Tamsin patch on MME 1.5.0-sage.4.

Synthetic features and mocked transcription only. No model download,
private audio or network access. Run via unittest discovery.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load_module("mme_boundary_generator", ROOT / "scripts" / "generate-mme.py")
N = load_module("mme_boundary_reader", ROOT / "scripts" / "mme_next.py")


class PitchBoundaryTest(unittest.TestCase):
    def contour(self, times, notes, voiced=None, start=0.0, end=10.0):
        if voiced is None:
            voiced = [m is not None for m in notes]
        return G.spoken_contour_turns(times, notes, voiced, start, end)

    def test_disconnected_runs_cannot_borrow_pitch(self):
        times = [round(i * .05, 3) for i in range(42)]
        notes = [48.0, 48.0] + [None] * 38 + [60.0, 60.0]
        points = self.contour(times, notes)
        self.assertEqual([(p["t_s"], p["pitch_midi"]) for p in points],
                         [(0.0, 48.0), (.05, 48.0), (2.0, 60.0), (2.05, 60.0)])
        self.assertEqual([p["run_index"] for p in points], [0, 0, 1, 1])
        self.assertEqual([p["kind"] for p in points], ["start", "end", "start", "end"])

    def test_later_run_cannot_change_earlier_run(self):
        times = [0, .05, .1, 2, 2.05]
        a = self.contour(times, [48, 48, None, 60, 60])
        b = self.contour(times, [48, 48, None, 72, 72])
        self.assertEqual([p for p in a if p["t_s"] < .1],
                         [p for p in b if p["t_s"] < .1])

    def test_explicit_unvoiced_frame_always_splits_even_a_short_gap(self):
        points = self.contour([0, .05, .1], [48, 55, 60], [True, False, True])
        self.assertEqual([p["pitch_midi"] for p in points], [48, 60])
        self.assertEqual([p["run_index"] for p in points], [0, 1])

    def test_missing_time_steps_also_split_runs(self):
        points = self.contour([0, .05, 2, 2.05], [48, 48, 60, 60])
        self.assertEqual([p["pitch_midi"] for p in points], [48, 48, 60, 60])
        self.assertEqual([p["run_index"] for p in points], [0, 0, 1, 1])

    def test_equal_pitch_runs_still_have_separate_anchors(self):
        points = self.contour([0, .05, .1, 2, 2.05], [48, 48, None, 48, 48])
        self.assertEqual([p["t_s"] for p in points], [0, .05, 2, 2.05])
        self.assertEqual([p["run_index"] for p in points], [0, 0, 1, 1])

    def test_nonfinite_and_null_pitch_break_runs(self):
        for missing in (None, float("nan"), float("inf")):
            with self.subTest(missing=missing):
                points = self.contour([0, .05, .1], [48, missing, 60], [True]*3)
                self.assertEqual([p["pitch_midi"] for p in points], [48, 60])
                self.assertEqual([p["run_index"] for p in points], [0, 1])

    def test_passage_bounds_and_empty_input(self):
        self.assertEqual(self.contour([], []), [])
        self.assertEqual(self.contour([0, .05], [None, None]), [])
        points = self.contour([0, .05, .1, .15], [30, 48, 60, 80], start=.05, end=.15)
        self.assertEqual([p["t_s"] for p in points], [.05, .1])
        self.assertTrue(all(.05 <= p["t_s"] < .15 for p in points))

    def test_same_run_jitter_filter_is_retained(self):
        points = self.contour([i*.05 for i in range(7)], [48, 48, 48, 72, 48, 48, 48])
        self.assertEqual([p["pitch_midi"] for p in points], [48, 48])
        self.assertEqual([p["run_index"] for p in points], [0, 0])

    def test_monotonic_motion_survives_within_a_run(self):
        points = self.contour([i*.05 for i in range(20)], list(range(48, 68)))
        self.assertGreater(points[-1]["pitch_midi"], points[0]["pitch_midi"] + 10)
        self.assertEqual(points[0]["kind"], "start")
        self.assertEqual(points[-1]["kind"], "end")

    def test_repeated_or_reversed_time_steps_are_not_smoothed_together(self):
        points = self.contour([0, .05, .05, .1], [48, 48, 60, 60])
        self.assertEqual([p["pitch_midi"] for p in points], [48, 48, 60, 60])
        self.assertEqual([p["run_index"] for p in points], [0, 0, 1, 1])


class DiagnosticBoundaryTest(unittest.TestCase):
    def candidate(self, start=1.0, end=2.0, status="contradiction_silence", text="REJECTED"):
        return {"word": text, "start_s": start, "end_s": end,
                "probability": .99, "status": status}

    def object(self, candidates):
        return {
            "meta": {"duration_s": 60.0, "slug": "boundary-test"},
            "spoken_word": {
                "available": True, "duration_s": 60.0, "words": [], "full_text": "",
                "word_candidates": candidates, "tracks": {}, "pauses": [],
                "passages": [
                    {"start_s": 0, "end_s": 40, "words": [], "contour_turns": []},
                    {"start_s": 40, "end_s": 60, "words": [], "contour_turns": []},
                ],
                "transcription_status": {"state": "completed", "attempted": True,
                                         "available": True, "flagged": candidates},
            },
        }

    def local(self, obj, index):
        return N.make_spoken_slice(obj, index)["sensory"]["spoken_word"]["transcription_status"]

    def test_invalid_label_defers_even_numeric_plausible_intervals(self):
        obj = self.object([self.candidate(status="invalid_timing")])
        for i in range(2):
            self.assertEqual(self.local(obj, i)["flagged_in_passage"], [])

    def test_malformed_intervals_are_not_used_even_without_invalid_label(self):
        intervals = [(50, 5), (2, 2), (-1, 2), (1, 61), (None, 2), (1, None),
                     ("1", 2), (False, 2), (0, True), (float("nan"), 2),
                     (float("-inf"), 2), (1, float("inf")), (10**400, 2)]
        for start, end in intervals:
            with self.subTest(start=start, end=end):
                obj = self.object([self.candidate(start, end)])
                for i in range(2):
                    self.assertEqual(self.local(obj, i)["flagged_in_passage"], [])

    def test_valid_rejected_words_arrive_once_by_completion(self):
        obj = self.object([self.candidate(39.8, 40, text="EDGE"),
                           self.candidate(39.8, 40.3, text="CROSS"),
                           self.candidate(50, 50.5, text="LATER")])
        self.assertEqual([c["word"] for c in self.local(obj, 0)["flagged_in_passage"]], ["EDGE"])
        self.assertEqual([c["word"] for c in self.local(obj, 1)["flagged_in_passage"]], ["CROSS", "LATER"])

    def test_final_summary_retains_invalid_evidence_without_mutation(self):
        obj = self.object([self.candidate(50, 5, status="invalid_timing", text="INVALID_SECRET")])
        before = copy.deepcopy(obj)
        for i in range(2):
            self.assertNotIn("INVALID_SECRET", json.dumps(N.make_spoken_slice(obj, i)))
        with tempfile.TemporaryDirectory() as tmp:
            summary = N.make_summary(obj, Path(tmp)/"obj.json", Path(tmp)/"journal.json")
        self.assertIn("INVALID_SECRET", json.dumps(summary))
        self.assertEqual(obj, before)

    def test_missing_duration_uses_final_passage_bound(self):
        obj = self.object([self.candidate(50, 51)])
        del obj["spoken_word"]["duration_s"]
        self.assertEqual(self.local(obj, 0)["flagged_in_passage"], [])
        self.assertEqual(len(self.local(obj, 1)["flagged_in_passage"]), 1)

    def test_invalid_duration_does_not_authorize_diagnostic_release(self):
        for duration in (None, float("inf"), False, -1):
            with self.subTest(duration=duration):
                obj = self.object([self.candidate()])
                obj["spoken_word"]["duration_s"] = duration
                self.assertEqual(self.local(obj, 0)["flagged_in_passage"], [])

    def test_runtime_status_is_visible_without_global_counts(self):
        obj = self.object([self.candidate(50, 51)])
        obj["spoken_word"]["transcription_status"].update(candidates=999, accepted_words=999)
        status = self.local(obj, 0)
        self.assertEqual(status["state"], "completed")
        self.assertTrue(status["available"])
        self.assertNotIn("candidates", status)
        self.assertNotIn("accepted_words", status)
        self.assertEqual(status["flagged_in_passage"], [])

    def test_generator_to_reader_invalid_candidate_regression(self):
        sr, duration = 22050, 60.0
        candidate = {"word": "FUTURE_INVALID_SECRET", "start_s": 50,
                     "end_s": 5, "probability": .99}
        times = np.arange(0, duration, .05).tolist()
        tracks = {"t_s": times, "pitch_hz": [None]*len(times),
                  "pitch_midi": [None]*len(times), "voiced": [False]*len(times),
                  "rms": [0.0]*len(times), "peak_rms": 0.0}
        with mock.patch.dict(sys.modules, {"faster_whisper": types.ModuleType("faster_whisper")}), \
             mock.patch.object(G, "_vocal_whisper_pass", return_value=([{"words": [candidate]}], {})), \
             mock.patch.object(G, "spoken_acoustic_tracks", return_value=tracks):
            sw = G.analyze_spoken_word(np.zeros(round(sr*duration), dtype=np.float32), sr, duration)
        self.assertEqual(sw["word_candidates"][0]["status"], "invalid_timing")
        obj = {"meta": {"duration_s": duration, "slug": "integration"}, "spoken_word": sw}
        for i in range(len(sw["passages"])):
            self.assertNotIn("FUTURE_INVALID_SECRET", json.dumps(N.make_spoken_slice(obj, i)))


if __name__ == "__main__":
    unittest.main()
