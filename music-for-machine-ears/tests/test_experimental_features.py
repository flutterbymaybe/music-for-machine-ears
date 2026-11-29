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


class ExperimentalFeatureTest(unittest.TestCase):
    def make_audio(self, path: Path):
        sr = 22050
        rng = np.random.default_rng(7)
        chunks = []
        for duration, kind in [(6, "center"), (6, "wide"), (6, "noise"), (6, "bright")]:
            n = int(sr * duration)
            t = np.arange(n) / sr
            if kind == "center":
                l = r = 0.12 * np.sin(2 * np.pi * 220 * t)
            elif kind == "wide":
                l = 0.18 * np.sin(2 * np.pi * 220 * t)
                r = 0.18 * np.sin(2 * np.pi * 330 * t + 0.8)
            elif kind == "noise":
                l = 0.10 * rng.standard_normal(n)
                r = 0.10 * rng.standard_normal(n)
            else:
                l = 0.08 * np.sin(2 * np.pi * 1760 * t) + 0.04 * np.sin(2 * np.pi * 3520 * t)
                r = 0.08 * np.sin(2 * np.pi * 1760 * t + 0.2) + 0.04 * np.sin(2 * np.pi * 3520 * t + 0.5)
            chunks.append(np.column_stack([l, r]))
        y = np.clip(np.concatenate(chunks, axis=0), -0.95, 0.95)
        wavfile.write(path, sr, (y * 32767).astype(np.int16))

    def test_generator_and_sequential_delivery(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = td / "synthetic.wav"
            out = td / "out"
            out.mkdir()
            self.make_audio(audio)

            subprocess.run(
                [sys.executable, str(GEN), "--audio", str(audio), "--out_dir", str(out), "--title", "Synthetic"],
                check=True,
                capture_output=True,
                text=True,
            )
            sensory = out / "synthetic_sensory_object.json"
            self.assertTrue(sensory.exists())
            obj = json.loads(sensory.read_text(encoding="utf-8"))

            series = obj["time_series_1hz"]
            for key in (
                "spectral_flatness",
                "spectral_rolloff_85_hz",
                "harmonic_change",
                "structural_novelty",
            ):
                self.assertIn(key, series)
                self.assertEqual(len(series[key]), len(series["t_s"]))

            self.assertTrue(obj["spatial"]["available"])
            self.assertIn("rms_span_p95_minus_p10_db", obj["dynamics"]["summary"])
            self.assertIn("low_20_250", obj["spectral_bands"]["time_series_1hz"])
            candidates = [e for e in obj["structure"]["events"] if e["kind"] == "structural_change_candidate"]
            self.assertGreaterEqual(len(candidates), 1)

            state = td / "state"
            first = subprocess.run(
                [sys.executable, str(NEXT), str(sensory), "--state-dir", str(state)],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(first.stdout)
            self.assertEqual(payload["stage"], "slice")
            self.assertIn("dynamics", payload["sensory"])
            self.assertIn("spectral_bands", payload["sensory"])
            self.assertIn("spatial", payload["sensory"])

    def make_pitch_pulse_audio(self, path: Path):
        sr = 22050
        duration = 36
        t = np.arange(sr * duration) / sr
        y = np.zeros_like(t, dtype=float)

        # Three known pitch plateaus: A3, E4-ish, A4.
        for start, end, hz in [(0, 12, 220.0), (12, 24, 330.0), (24, 36, 440.0)]:
            a, b = int(start * sr), int(end * sr)
            tt = np.arange(b - a) / sr
            # Fundamental plus quiet harmonics creates a more music-like periodic source.
            y[a:b] += 0.12 * np.sin(2 * np.pi * hz * tt)
            y[a:b] += 0.035 * np.sin(2 * np.pi * hz * 2 * tt)
            y[a:b] += 0.018 * np.sin(2 * np.pi * hz * 3 * tt)

        # Known causal pulse change: 90 BPM for 18 s, then 140 BPM.
        for start, end, bpm in [(0, 18, 90.0), (18, 36, 140.0)]:
            for beat_t in np.arange(start, end, 60.0 / bpm):
                i = int(round(beat_t * sr))
                n = min(240, len(y) - i)
                if n > 1:
                    y[i:i+n] += 0.45 * np.hanning(n)

        stereo = np.column_stack([y, y * 0.98])
        stereo = np.clip(stereo, -0.95, 0.95)
        wavfile.write(path, sr, (stereo * 32767).astype(np.int16))

    def test_salient_pitch_and_causal_local_pulse(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = td / "pitch-pulse.wav"
            out = td / "out"
            out.mkdir()
            self.make_pitch_pulse_audio(audio)

            subprocess.run(
                [sys.executable, str(GEN), "--audio", str(audio), "--out_dir", str(out), "--title", "Pitch Pulse"],
                check=True,
                capture_output=True,
                text=True,
            )
            sensory = out / "pitch-pulse_sensory_object.json"
            obj = json.loads(sensory.read_text(encoding="utf-8"))

            melodic = obj["melodic_contour"]
            self.assertTrue(melodic["available"])
            pitches = melodic["time_series_1hz"]["salient_pitch_hz"]

            def median_known(a, b):
                values = [x for x in pitches[a:b] if x is not None]
                self.assertTrue(values)
                return float(np.median(values))

            self.assertTrue(205.0 <= median_known(2, 10) <= 235.0)
            self.assertTrue(310.0 <= median_known(14, 22) <= 350.0)
            self.assertTrue(415.0 <= median_known(26, 34) <= 465.0)

            local = obj["local_pulse"]["time_series_1hz"]
            self.assertIsNone(local["tempo_bpm"][3])  # not enough elapsed context yet
            early = [x for x in local["tempo_bpm"][10:17] if x is not None]
            late = [x for x in local["tempo_bpm"][30:35] if x is not None]
            self.assertTrue(early)
            self.assertTrue(late)
            self.assertTrue(84.0 <= float(np.median(early)) <= 96.0)
            self.assertTrue(132.0 <= float(np.median(late)) <= 148.0)

            state = td / "state"
            first = subprocess.run(
                [sys.executable, str(NEXT), str(sensory), "--state-dir", str(state)],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(first.stdout)
            self.assertIn("melodic_contour", payload["sensory"])
            self.assertIn("local_pulse", payload["sensory"])
            self.assertLess(max(payload["sensory"]["local_pulse"]["t_s"]), 20)

    def triad_section(self, sr, freqs, duration_s, amp=0.12):
        n = int(sr * duration_s)
        t = np.arange(n) / sr
        y = np.zeros(n)
        for hz in freqs:
            y += amp * np.sin(2 * np.pi * hz * t)
            y += 0.35 * amp * np.sin(2 * np.pi * hz * 2 * t)
            y += 0.18 * amp * np.sin(2 * np.pi * hz * 3 * t)
        return y

    def write_stereo(self, path, y):
        stereo = np.column_stack([y, y * 0.98])
        stereo = np.clip(stereo, -0.95, 0.95)
        wavfile.write(path, 22050, (stereo * 32767).astype(np.int16))

    def generate_object(self, td, audio, title, slug_stem):
        out = td / "out"
        out.mkdir(exist_ok=True)
        subprocess.run(
            [sys.executable, str(GEN), "--audio", str(audio), "--out_dir", str(out), "--title", title],
            check=True,
            capture_output=True,
            text=True,
        )
        sensory = out / f"{slug_stem}_sensory_object.json"
        self.assertTrue(sensory.exists())
        return sensory, json.loads(sensory.read_text(encoding="utf-8"))

    def make_aba_audio(self, path):
        sr = 22050
        a = self.triad_section(sr, [261.63, 329.63, 392.00], 10)   # C major
        b = self.triad_section(sr, [185.00, 233.08, 277.18], 10)   # F# major (disjoint pitch classes)
        y = np.concatenate([a, b, a.copy()])                        # A B A, second A sample-identical
        self.write_stereo(path, y)
        return y

    def test_recurrence_repeated_section(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = td / "aba.wav"
            self.make_aba_audio(audio)
            _, obj = self.generate_object(td, audio, "ABA", "aba")

            rec = obj["recurrence"]["time_series_1hz"]
            # Second A spans 20-30 s. For t in 23..28 the trailing 4 s window
            # lies fully inside the second A, and the identical first A must
            # be found across the gap at candidate strength.
            sims = []
            for t in range(23, 29):
                self.assertTrue(rec["candidate"][t], f"second {t} should be a recurrence candidate")
                self.assertIsNotNone(rec["best_similarity"][t])
                sims.append(rec["best_similarity"][t])
                # The match must land inside the first A (0-10 s), not in B.
                self.assertLessEqual(rec["match_end_s"][t], 10)
                self.assertGreaterEqual(rec["match_start_s"][t], 0)
            self.assertGreaterEqual(float(np.median(sims)), 0.95)
            self.assertGreaterEqual(obj["recurrence"]["summary"]["seconds_with_candidate"], 6)

    def test_recurrence_control_no_false_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = td / "control.wav"
            sr = 22050
            sections = [
                [261.63, 329.63, 392.00],   # C major
                [311.13, 392.00, 466.16],   # Eb major (shares only G)
                [185.00, 233.08, 277.18],   # F# major
                [220.00, 277.18, 329.63],   # A major (shares only C# / E with earlier sections)
            ]
            y = np.concatenate([self.triad_section(sr, freqs, 8) for freqs in sections])
            self.write_stereo(audio, y)
            _, obj = self.generate_object(td, audio, "Control", "control")

            rec = obj["recurrence"]["time_series_1hz"]
            gate = obj["recurrence"]["similarity_gate"]
            self.assertFalse(any(rec["candidate"]), "non-repeating control produced a confident recurrence")
            scored = [s for s in rec["best_similarity"] if s is not None]
            self.assertTrue(scored, "control should still produce (sub-gate) similarity scores")
            self.assertLess(max(scored), gate)

    def test_recurrence_sequential_no_leak_and_causality(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = td / "aba.wav"
            y = self.make_aba_audio(audio)
            sensory, obj = self.generate_object(td, audio, "ABA", "aba")

            rec = obj["recurrence"]["time_series_1hz"]
            # Structural causality: every reported match window ends well
            # before its own second (minimum-gap causal matching).
            for t, end in enumerate(rec["match_end_s"]):
                if end is not None:
                    self.assertLess(end, t)

            # Delivery: the first 20 s slice may only summarize recurrences
            # whose current second and matched range lie inside the slice.
            state = td / "state"
            first = subprocess.run(
                [sys.executable, str(NEXT), str(sensory), "--state-dir", str(state)],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(first.stdout)
            self.assertIn("recurrence", payload["sensory"])
            strongest = payload["sensory"]["recurrence"]["strongest_candidate_in_slice"]
            if strongest is not None:
                self.assertLess(strongest["t_s"], 20)
                self.assertLessEqual(strongest["match_end_s"], 20)

            # Truncation causality: values at seconds 15-19 computed from the
            # full song must be identical when the audio ends at 24 s,
            # because those seconds may only use audio at or before them.
            truncated = td / "aba_trunc.wav"
            sr = 22050
            self.write_stereo(truncated, y[: 24 * sr])
            _, obj_trunc = self.generate_object(td, truncated, "ABA Trunc", "aba-trunc")
            rec_trunc = obj_trunc["recurrence"]["time_series_1hz"]
            for t in range(15, 20):
                self.assertIsNotNone(rec["best_similarity"][t])
                self.assertIsNotNone(rec_trunc["best_similarity"][t])
                self.assertAlmostEqual(rec["best_similarity"][t], rec_trunc["best_similarity"][t], places=9)
                self.assertEqual(rec["match_start_s"][t], rec_trunc["match_start_s"][t])
                self.assertEqual(rec["match_end_s"][t], rec_trunc["match_end_s"][t])


if __name__ == "__main__":
    unittest.main()
