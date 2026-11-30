import json
import os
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


def whisper_available():
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


# Ground-truth fixtures live outside the repository (one is a short clip
# extracted from a private video; the other is a song from Sage's own
# library), so these tests skip cleanly wherever they are absent. Override
# with MME_TEST_VOCAL_AUDIO / MME_TEST_INSTRUMENTAL_AUDIO if needed.
VOCAL_FIXTURE = Path(os.environ.get("MME_TEST_VOCAL_AUDIO", "/tmp/hiatus/audio.wav"))
INSTRUMENTAL_FIXTURE = Path(os.environ.get(
    "MME_TEST_INSTRUMENTAL_AUDIO",
    str(Path.home() / "workspace" / "sage" / "music" / "audio" / "First_Test_in_the_New_House.mp3"),
))


def run_gen(audio, out_dir, slug, extra=()):
    subprocess.run(
        [sys.executable, str(GEN), "--audio", str(audio), "--out_dir", str(out_dir),
         "--slug", slug, *extra],
        check=True,
        capture_output=True,
        text=True,
    )
    sensory = out_dir / f"{slug}_sensory_object.json"
    assert sensory.exists(), f"generator did not write {sensory}"
    return sensory, json.loads(sensory.read_text(encoding="utf-8"))


def run_next(sensory, state_dir, note=None):
    args = [sys.executable, str(NEXT), str(sensory), "--state-dir", str(state_dir)]
    if note is not None:
        args += ["--note", note]
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


class VocalDegradationTest(unittest.TestCase):
    def make_audio(self, path: Path):
        sr = 22050
        t = np.arange(sr * 12) / sr
        y = 0.12 * np.sin(2 * np.pi * 220 * t)
        stereo = np.clip(np.column_stack([y, y * 0.98]), -0.95, 0.95)
        wavfile.write(path, sr, (stereo * 32767).astype(np.int16))

    def test_vocals_block_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            audio = td / "tone.wav"
            out = td / "out"
            out.mkdir()
            self.make_audio(audio)

            sensory, obj = run_gen(audio, out, "tone", extra=("--no-vocals",))
            voc = obj["vocals"]
            self.assertFalse(voc["available"])
            self.assertEqual(voc["presence"], "uncertain")
            self.assertEqual(voc["confidence"], 0.0)
            self.assertEqual(voc["transcript"], [])
            self.assertEqual(voc["full_text"], "")
            activity = voc["time_series_1hz"]["vocal_activity"]
            self.assertEqual(len(activity), 12)
            self.assertTrue(all(v == 0.0 for v in activity))
            self.assertIn("reason", voc["evidence"])

            payload = run_next(sensory, td / "state")
            self.assertEqual(payload["stage"], "slice")
            self.assertIn("vocals", payload["sensory"])
            self.assertEqual(payload["sensory"]["vocals"]["lyrics"], [])


class VocalDigestNoLeakTest(unittest.TestCase):
    def make_object(self, path: Path):
        duration = 80
        obj = {
            "meta": {"duration_s": float(duration), "slug": "fake", "title": "Fake"},
            "time_series_1hz": {
                "t_s": list(range(duration)),
                "energy_rms": [0.1] * duration,
            },
            "vocals": {
                "available": True,
                "method": "test fixture",
                "provenance": "test fixture",
                "presence": "present",
                "confidence": 0.9,
                "evidence": {"whisper_coverage": 0.5},
                "transcript": [
                    {"start": 5.0, "end": 9.0, "text": "line one"},
                    {"start": 65.0, "end": 69.0, "text": "line two"},
                ],
                "full_text": "line one line two",
                "note": "test fixture",
                "time_series_1hz": {
                    "t_s": list(range(duration)),
                    "vocal_activity": [0.8] * duration,
                },
            },
        }
        path.write_text(json.dumps(obj), encoding="utf-8")

    def test_lyrics_surface_in_sequence_and_verdict_withheld(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sensory = td / "fake_sensory_object.json"
            self.make_object(sensory)
            state = td / "state"

            first = run_next(sensory, state)
            self.assertEqual(first["stage"], "slice")
            voc = first["sensory"]["vocals"]
            self.assertEqual([line["text"] for line in voc["lyrics"]], ["line one"])
            self.assertLess(max(voc["time_series_1hz"]["t_s"]), 20)
            # The whole-track verdict must not leak into a slice.
            self.assertNotIn("presence", voc)
            self.assertNotIn("full_text", voc)

            second = run_next(sensory, state, note="n1")
            self.assertEqual(second["sensory"]["vocals"]["lyrics"], [])
            third = run_next(sensory, state, note="n2")
            self.assertEqual(third["sensory"]["vocals"]["lyrics"], [])
            fourth = run_next(sensory, state, note="n3")
            self.assertEqual(
                [line["text"] for line in fourth["sensory"]["vocals"]["lyrics"]],
                ["line two"],
            )

            summary = run_next(sensory, state, note="n4")
            self.assertEqual(summary["stage"], "summary")
            gvoc = summary["global"]["vocals"]
            self.assertEqual(gvoc["presence"], "present")
            self.assertEqual(gvoc["full_text"], "line one line two")


@unittest.skipUnless(whisper_available(), "faster-whisper not installed")
class VocalGroundTruthTest(unittest.TestCase):
    @unittest.skipUnless(VOCAL_FIXTURE.exists(), f"vocal fixture missing: {VOCAL_FIXTURE}")
    def test_soft_male_vocal_detected_and_transcribed(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = td / "out"
            out.mkdir()
            _, obj = run_gen(VOCAL_FIXTURE, out, "hiatus")
            voc = obj["vocals"]
            self.assertTrue(voc["available"])
            self.assertEqual(voc["presence"], "present")
            normalized = voc["full_text"].lower().replace("’", "'").replace("'", "")
            self.assertIn("the world is asleep", normalized)
            self.assertIn("citys a ghost", normalized)
            self.assertTrue(voc["transcript"])
            activity = voc["time_series_1hz"]["vocal_activity"]
            self.assertGreater(max(activity), 0.5)

    @unittest.skipUnless(INSTRUMENTAL_FIXTURE.exists(), f"instrumental fixture missing: {INSTRUMENTAL_FIXTURE}")
    def test_instrumental_verdict_absent(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = td / "out"
            out.mkdir()
            _, obj = run_gen(INSTRUMENTAL_FIXTURE, out, "first-test")
            voc = obj["vocals"]
            self.assertTrue(voc["available"])
            self.assertEqual(voc["presence"], "absent")
            self.assertEqual(voc["full_text"], "")
            self.assertEqual(voc["transcript"], [])
            activity = voc["time_series_1hz"]["vocal_activity"]
            self.assertTrue(all(v == 0.0 for v in activity))


if __name__ == "__main__":
    unittest.main()
