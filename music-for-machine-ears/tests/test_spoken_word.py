import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "scripts" / "generate-mme.py"
NEXT = ROOT / "scripts" / "mme_next.py"
SR = 22050


def run_gen(audio, out_dir, slug, extra=()):
    subprocess.run(
        [sys.executable, str(GEN), "--audio", str(audio), "--out_dir", str(out_dir),
         "--slug", slug, "--mode", "speech", "--no-vocals",
         "--no-speech-transcription", *extra],
        check=True, capture_output=True, text=True)
    sensory = out_dir / f"{slug}_sensory_object.json"
    assert sensory.exists()
    return sensory, json.loads(sensory.read_text(encoding="utf-8"))


def run_next(sensory, state_dir, note=None):
    args = [sys.executable, str(NEXT), str(sensory), "--state-dir", str(state_dir)]
    if note is not None:
        args += ["--note", note]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def make_reading(path, scale=1.0):
    # 0-3s 140 Hz, 3-4.2s silence, 4.2-7s 190 Hz, 7-7.8s silence,
    # 7.8-11s glide 170->115 Hz. Known pitch/pause ground truth.
    t_total = 11.0
    y = np.zeros(int(SR * t_total), dtype=float)
    def tone(t0, t1, f0, f1=None):
        idx = slice(int(t0 * SR), int(t1 * SR))
        n = idx.stop - idx.start
        freq = np.full(n, float(f0)) if f1 is None else np.linspace(f0, f1, n)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        y[idx] = 0.25 * np.sin(phase)
    tone(0, 3, 140)
    tone(4.2, 7, 190)
    tone(7.8, 11, 170, 115)
    y = np.clip(y * scale, -0.95, 0.95)
    wavfile.write(path, SR, (y * 32767).astype(np.int16))


def median_pitch(obj, t0, t1):
    tr = obj["spoken_word"]["tracks"]
    vals = [p for t, p, v in zip(tr["t_s"], tr["pitch_hz"], tr["voiced"])
            if v and p is not None and t0 <= t < t1]
    return float(np.median(vals)) if vals else None


class SpokenAcousticTest(unittest.TestCase):
    def test_pauses_pitch_and_passages_without_transcription(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio, out = td / "reading.wav", td / "out"; out.mkdir()
            make_reading(audio)
            _, obj = run_gen(audio, out, "reading")
            sw = obj["spoken_word"]
            # Acoustic path is available even with no transcription layer.
            self.assertTrue(sw["available"])
            self.assertEqual(sw["words"], [])
            # Pitch ground truth per segment.
            self.assertAlmostEqual(median_pitch(obj, 0.3, 2.7), 140, delta=8)
            self.assertAlmostEqual(median_pitch(obj, 4.5, 6.7), 190, delta=8)
            glide_start = median_pitch(obj, 8.0, 8.8)
            glide_end = median_pitch(obj, 10.0, 10.8)
            self.assertGreater(glide_start, glide_end + 20)
            # Pauses located where silence was placed.
            pauses = sw["pauses"]
            self.assertGreaterEqual(len(pauses), 2)
            self.assertTrue(any(abs(p["start_s"] - 3.0) < 0.35 and p["duration_s"] > 0.8 for p in pauses))
            self.assertTrue(any(abs(p["start_s"] - 7.0) < 0.35 for p in pauses))
            # Unvoiced gaps are null, never interpolated pitch.
            tr = sw["tracks"]
            gap = [p for t, p in zip(tr["t_s"], tr["pitch_hz"]) if 3.4 <= t < 3.9]
            self.assertTrue(all(p is None for p in gap))
            # Grouping policy (min/target/max): an 11 s reading is one
            # passage; pauses remain independent events, not confetti.
            self.assertEqual(len(sw["passages"]), 1)
            self.assertEqual(sw["passages"][0]["start_s"], 0.0)
            self.assertEqual(sw["passages"][0]["end_s"], 11.0)
            # Transcription status is visible, not a silent empty text.
            self.assertIn("transcription_status", sw)
            self.assertFalse(sw["transcription_status"]["attempted"])
            # Settings recorded for traceability (Tamsin safeguard).
            self.assertIn("pause_min_s", sw["settings"])

    def test_amplitude_control_changes_level_not_performance(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = td / "out"; out.mkdir()
            a1, a2 = td / "r1.wav", td / "r2.wav"
            make_reading(a1, scale=1.0)
            make_reading(a2, scale=0.5)
            _, o1 = run_gen(a1, out, "r1")
            _, o2 = run_gen(a2, out, "r2")
            self.assertAlmostEqual(median_pitch(o1, 0.3, 2.7), median_pitch(o2, 0.3, 2.7), delta=4)
            p1 = [(round(p["start_s"], 1), round(p["duration_s"], 1)) for p in o1["spoken_word"]["pauses"]]
            p2 = [(round(p["start_s"], 1), round(p["duration_s"], 1)) for p in o2["spoken_word"]["pauses"]]
            self.assertEqual(p1, p2)
            m1 = o1["spoken_word"]["passages"][0]["mean_rms"]
            m2 = o2["spoken_word"]["passages"][0]["mean_rms"]
            self.assertAlmostEqual(m2 / m1, 0.5, delta=0.12)


class SpokenDeliveryTest(unittest.TestCase):
    def make_object(self, path):
        duration = 60
        obj = {
            "meta": {"duration_s": float(duration), "slug": "fake", "title": "Fake"},
            "time_series_1hz": {"t_s": list(range(duration)), "energy_rms": [0.1] * duration},
            "spoken_word": {
                "available": True, "method": "test", "provenance": "test",
                "settings": {}, "transcript_note": "test",
                "full_text": "hello world again",
                "transcription_status": {
                    "state": "completed", "attempted": True, "available": True,
                    "note": "test", "accepted_words": 2, "candidates": 3,
                    "flagged": [{"word": "FUTURE_SECRET", "start_s": 50.0,
                                 "end_s": 50.5, "status": "contradiction_silence"}],
                },
                "word_candidates": [
                    {"word": "FUTURE_SECRET", "start_s": 50.0, "end_s": 50.5,
                     "probability": 0.99, "status": "contradiction_silence"},
                ],
                "words": [
                    {"word": "hello", "start_s": 5.0, "end_s": 5.4, "probability": 0.9},
                    {"word": "again", "start_s": 45.0, "end_s": 45.5, "probability": 0.9},
                ],
                "tracks": {
                    "t_s": [i * 0.5 for i in range(120)],
                    "pitch_hz": [150.0] * 120, "pitch_midi": [55.0] * 120,
                    "voiced": [True] * 120, "rms": [0.2] * 120,
                },
                "pauses": [{"start_s": 29.0, "end_s": 35.0, "duration_s": 6.0}],
                "passages": [
                    {"index": 0, "start_s": 0.0, "end_s": 30.0, "text": "hello",
                     "words": [{"word": "hello", "start_s": 5.0, "end_s": 5.4, "probability": 0.9}],
                     "contour_turns": [], "mean_rms": 0.2, "pauses_within": []},
                    {"index": 1, "start_s": 30.0, "end_s": 60.0, "text": "again",
                     "words": [{"word": "again", "start_s": 45.0, "end_s": 45.5, "probability": 0.9}],
                     "contour_turns": [], "mean_rms": 0.2, "pauses_within": []},
                ],
                "note": "test",
            },
        }
        path.write_text(json.dumps(obj), encoding="utf-8")

    def test_words_and_pause_do_not_leak_across_passage(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sensory = td / "fake_sensory_object.json"
            self.make_object(sensory)
            first = run_next(sensory, td / "state")
            self.assertEqual(first["mode"], "spoken_word")
            sw = first["sensory"]["spoken_word"]
            # Compact surface: no full frame arrays in the listening view.
            self.assertNotIn("tracks", sw)
            self.assertIn("transcription_status", sw)
            # Diagnostics are passage-local: no future text or counts.
            self.assertNotIn("FUTURE_SECRET", json.dumps(first))
            self.assertEqual(sw["transcription_status"]["words_in_passage"], 1)
            self.assertEqual(sw["transcription_status"]["flagged_in_passage"], [])
            self.assertEqual([w["word"] for w in sw["words"]], ["hello"])
            # Pause crossing the boundary: only 1s observed, ongoing,
            # its full 6s duration must not arrive early.
            self.assertEqual(len(sw["pauses"]), 1)
            self.assertEqual(sw["pauses"][0]["observed_duration_s"], 1.0)
            self.assertTrue(sw["pauses"][0]["ongoing"])
            second = run_next(sensory, td / "state", note="n1")
            sw2 = second["sensory"]["spoken_word"]
            self.assertEqual([w["word"] for w in sw2["words"]], ["again"])
            self.assertTrue(sw2["pauses"][0]["started_before_passage"])
            summary = run_next(sensory, td / "state", note="n2")
            self.assertEqual(summary["stage"], "summary")
            self.assertEqual(summary["global"]["spoken_word"]["full_text"], "hello world again")
            self.assertEqual(summary["global"]["spoken_word"]["pauses"][0]["duration_s"], 6.0)


class SpokenReviewRegressionTest(unittest.TestCase):
    """Tamsin's review cases, as deterministic regressions."""

    @classmethod
    def setUpClass(cls):
        import importlib.util, types
        spec = importlib.util.spec_from_file_location("gen_mme", GEN)
        cls.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)
        sys.modules.setdefault("faster_whisper", types.SimpleNamespace())

    def fake_tracks(self, duration=41.0, silent=False):
        times = [round(i * 0.5, 3) for i in range(int(duration * 2))]
        rms = [0.0 if silent else 0.2] * len(times)
        return {"t_s": times, "pitch_hz": [None if silent else 150.0] * len(times),
                "pitch_midi": [None if silent else 55.0] * len(times),
                "voiced": [not silent] * len(times), "rms": rms,
                "peak_rms": 0.0 if silent else 0.2}

    def test_crossing_word_released_by_completion(self):
        m = self.m
        orig_tracks, orig_pass = m.spoken_acoustic_tracks, m._vocal_whisper_pass
        try:
            m.spoken_acoustic_tracks = lambda y, sr, d: self.fake_tracks(41.0)
            m._vocal_whisper_pass = lambda y16, model, initial_prompt=None: (
                [{"start": 39.8, "end": 40.3, "text": "crossing",
                  "avg_logprob": -0.1, "no_speech_prob": 0.1,
                  "_word_probs": [0.99],
                  "words": [{"word": "crossing", "start_s": 39.8,
                             "end_s": 40.3, "probability": 0.99}]}], {})
            out = m.analyze_spoken_word(np.zeros(1000), 22050, 41.0)
        finally:
            m.spoken_acoustic_tracks, m._vocal_whisper_pass = orig_tracks, orig_pass
        first, second = out["passages"][0], out["passages"][1]
        self.assertEqual(first["words"], [])
        self.assertEqual([w["word"] for w in second["words"]], ["crossing"])
        self.assertEqual(second["words"][0]["start_s"], 39.8)

    def test_word_over_exact_silence_is_flagged_not_delivered(self):
        m = self.m
        orig_tracks, orig_pass = m.spoken_acoustic_tracks, m._vocal_whisper_pass
        try:
            m.spoken_acoustic_tracks = lambda y, sr, d: self.fake_tracks(2.0, silent=True)
            m._vocal_whisper_pass = lambda y16, model, initial_prompt=None: (
                [{"start": 0.2, "end": 0.8, "text": "fabricated",
                  "avg_logprob": -0.1, "no_speech_prob": 0.1,
                  "_word_probs": [0.99],
                  "words": [{"word": "fabricated", "start_s": 0.2,
                             "end_s": 0.8, "probability": 0.99}]}], {})
            out = m.analyze_spoken_word(np.zeros(1000), 22050, 2.0)
        finally:
            m.spoken_acoustic_tracks, m._vocal_whisper_pass = orig_tracks, orig_pass
        self.assertEqual(out["words"], [])
        self.assertEqual(out["full_text"], "")
        self.assertEqual(out["word_candidates"][0]["status"], "contradiction_silence")
        # All-silent recording is itself one pause.
        self.assertEqual(len(out["pauses"]), 1)
        self.assertEqual(out["pauses"][0]["duration_s"], 2.0)

    def test_short_word_over_silence_and_empty_success_state(self):
        m = self.m
        orig_tracks, orig_pass = m.spoken_acoustic_tracks, m._vocal_whisper_pass
        try:
            m.spoken_acoustic_tracks = lambda y, sr, d: self.fake_tracks(2.0, silent=True)
            m._vocal_whisper_pass = lambda y16, model, initial_prompt=None: (
                [{"start": 0.01, "end": 0.02, "text": "tiny",
                  "avg_logprob": -0.1, "no_speech_prob": 0.1,
                  "_word_probs": [0.99],
                  "words": [{"word": "tiny", "start_s": 0.01,
                             "end_s": 0.02, "probability": 0.99}]}], {})
            out = m.analyze_spoken_word(np.zeros(44100), 22050, 2.0)
            self.assertEqual(out["words"], [])
            self.assertEqual(out["word_candidates"][0]["status"], "contradiction_silence")
            m._vocal_whisper_pass = lambda y16, model, initial_prompt=None: ([], {})
            empty = m.analyze_spoken_word(np.zeros(44100), 22050, 2.0)
            self.assertEqual(empty["transcription_status"]["state"], "completed")
            self.assertTrue(empty["transcription_status"]["available"])
            self.assertEqual(empty["transcription_status"]["accepted_words"], 0)
        finally:
            m.spoken_acoustic_tracks, m._vocal_whisper_pass = orig_tracks, orig_pass

    def test_intensity_turns_distinguish_moved_energy(self):
        m = self.m
        times = [i * 0.5 for i in range(20)]
        a = [0.1] * 4 + [0.3] * 4 + [0.2] * 4 + [0.4] * 4 + [0.1] * 4
        b = [0.1] * 4 + [0.4] * 4 + [0.2] * 4 + [0.3] * 4 + [0.1] * 4
        ta = m.spoken_intensity_turns(times, a, 0.0, 10.0)
        tb = m.spoken_intensity_turns(times, b, 0.0, 10.0)
        self.assertNotEqual([(x["t_s"], x["rms"]) for x in ta],
                            [(x["t_s"], x["rms"]) for x in tb])
        # Amplitude scaling keeps the same relative turns.
        a2 = [x * 0.5 for x in a]
        ta2 = m.spoken_intensity_turns(times, a2, 0.0, 10.0)
        self.assertEqual([x["t_s"] for x in ta], [x["t_s"] for x in ta2])

    def test_pause_edge_and_no_confetti(self):
        m = self.m
        times = [round(i * 0.05, 3) for i in range(20)]
        rms = [0.0] * 12 + [0.2] * 8  # silent until first active frame at 0.60
        tracks = {"t_s": times, "rms": rms, "peak_rms": 0.2}
        pauses = m.spoken_detect_pauses(tracks, duration_s=1.0)
        self.assertEqual(pauses[0]["end_s"], 0.6)
        many = [{"start_s": float(s), "end_s": float(s + 1), "duration_s": 1.0}
                for s in range(1, 20, 2)]
        passages = m.spoken_build_passages(many, 20.0)
        self.assertLessEqual(len(passages), 2)


if __name__ == "__main__":
    unittest.main()

