import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from aircraft_doppler import desktop


class DesktopTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.audio = self.folder / "test clip.wav"
        wavfile.write(self.audio, 8000, np.zeros(16000, dtype=np.int16))
        self.values = dict(first=str(self.audio), first_time="2026-05-17 02:38:18.331+10:00",
                           second="", second_time="", center="37.69, -121.82", height="auto", weather=False)

    def test_suggest_only_explicit_zoned_times(self):
        self.assertEqual(desktop.filename_time("sample_2026-05-16T16-38-18.331Z.wav"), "2026-05-16T16:38:18.331Z")
        for name in ("sample_2026-05-16T16-38-18.mp4", "sample_2026-05-16T99-38-18Z.wav", "recording.wav"):
            self.assertEqual(desktop.filename_time(name), "")

    def test_file_and_two_clip_settings(self):
        opts = desktop.recording_options(self.values)
        self.assertEqual(opts["start_utc"], "2026-05-16T16:38:18.331000+00:00")
        self.assertEqual(opts["area_center"], (37.69, -121.82, "auto"))
        self.assertTrue(opts["save_tracks"])
        self.assertIsNone(opts["weather"])
        self.assertIsNone(opts["tracks"])
        self.assertNotIn("published_reference", opts)
        self.assertNotIn("second_audio", opts)
        later = self.folder / "second.wav"
        later.touch()
        self.values.update(second=str(later), second_time="2026-05-16T17:19:46.927Z",
                           center="37.69 -121.82", height="90", weather=True)
        opts = desktop.recording_options(self.values)
        self.assertEqual(opts["second_audio"], later)
        self.assertEqual(opts["second_start_utc"], "2026-05-16T17:19:46.927000+00:00")
        self.assertEqual(opts["area_center"][2], 90.)
        self.assertEqual(opts["weather"], "auto")
        with self.assertRaisesRegex(ValueError, "earlier"):
            desktop.recording_options(dict(self.values, second_time="2026-05-16T16:30:00Z"))

    def test_invalid_input_stays_local_and_no_result_is_opened(self):
        for invalid in (dict(first=""), dict(first_time="2026-05-17 02:30:00"), dict(second=str(self.audio)),
                        dict(second_time="2026-05-18T16:00:00Z"), dict(center="12"), dict(center="2,nan"),
                        dict(center="91, -121"), dict(height="nan"), dict(height="50 feet")):
            messages = Queue()
            out = self.folder / "out"
            with self.subTest(values=invalid), patch.object(desktop, "locate_recording") as search:
                desktop._worker(dict(self.values, **invalid), out, messages)
                search.assert_not_called()
                self.assertFalse(out.exists())
                kind, text, path = messages.get_nowait()
                self.assertEqual(kind, "error")
                self.assertTrue(text)
                self.assertIsNone(path)

    def test_silence_runs_real_pipeline_without_downloading_or_showing_a_fix(self):
        out = self.folder / "out"
        messages = Queue()
        with patch("aircraft_doppler.intake.fetch_regional_tracks") as fetch:
            desktop._worker(self.values, out, messages)
            fetch.assert_not_called()
        first = messages.get_nowait()
        self.assertEqual(first[0], "progress")
        while not messages.empty():
            kind, message, report = messages.get_nowait()
        self.assertEqual(kind, "done")
        self.assertIn("No verified location", message)
        self.assertEqual(report, out / "result-map.html")
        self.assertTrue(report.is_file())
        self.assertNotIn("estimated_lat_lon", json.loads((out / "inference.json").read_text()))

    def test_demo_keeps_recording_form_separate(self):
        out = self.folder / "out"
        with patch.object(desktop, "example_inputs", return_value={"tracks": None}) as download, \
                patch.object(desktop, "locate_recording", return_value={
                    "status": "supported_under_model", "estimated_lat_lon": [12.34567, 10.01234]}) as search:
            message, report = desktop.analyze(None, out, lambda text: None)
        download.assert_called_once_with(out, showcase=True)
        self.assertEqual(search.call_args.kwargs["output"], out / "result")
        self.assertIn("12.34567", message)
        self.assertEqual(report, out / "result" / "result-map.html")
