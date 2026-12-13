"""Run the installed example path with a tiny in-memory copy of the archive format."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from http.client import IncompleteRead
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile

from aircraft_doppler import cli, example


def recording(frames):
    audio = BytesIO()
    with wave.open(audio, "wb") as dst:
        dst.setparams((1, 2, 48000, frames, "NONE", "not compressed"))
        dst.writeframes(bytes(2 * frames))
    return audio.getvalue()


class ExampleTests(unittest.TestCase):
    def install(self, mock):
        active = mock.start()
        self.addCleanup(mock.stop)
        return active

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "demo"
        stream = BytesIO()
        clips = []
        with ZipFile(stream, "w") as archive:
            for frames, (name, _, _) in enumerate(example.CLIPS, 4):
                payload = recording(frames)
                clips.append((name, hashlib.sha256(payload).hexdigest(), frames))
                archive.writestr("data/" + name, payload)
            archive.writestr("unrelated.txt", b"ignore this file")
        self.payload = stream.getvalue()
        self.clips = clips
        self.install(patch.object(example, "CLIPS", clips))
        self.install(patch.object(example, "ARCHIVE_BYTES", len(self.payload)))
        self.requests = self.install(patch.object(example, "urlopen", side_effect=self.download))

    def download(self, request, timeout):
        self.assertEqual(request.full_url, example.ARCHIVE)
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        response = BytesIO(self.payload[start:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(self.payload)}"}
        return response

    def test_only_verified_wavs_and_credit_are_staged(self):
        options = example.example_inputs(self.output)
        audio = self.output / "audio"
        self.assertEqual(set(audio.iterdir()), {options["audio"], options["second_audio"], audio / "SOURCE.txt"})
        self.assertIn("10.5281/zenodo.24075029", (audio / "SOURCE.txt").read_text())
        self.requests.reset_mock()
        self.assertEqual(example.stage(audio), 0)
        self.requests.assert_not_called()

    def test_showcase_selects_its_own_recordings_and_map_reference(self):
        clips = [(name, digest, frames) for name, (_, digest, frames) in
                 zip((entry[0] for entry in example.SHOWCASE), self.clips)]
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            for name, _, frames in clips:
                archive.writestr(name, recording(frames))
        self.payload = stream.getvalue()
        with patch.object(example, "SHOWCASE", clips), patch.object(example, "ARCHIVE_BYTES", len(self.payload)):
            options = example.example_inputs(self.output, showcase=True)
        self.assertEqual(options["audio"].name, example.SHOWCASE[0][0])
        self.assertEqual(options["second_audio"].name, example.SHOWCASE[1][0])
        self.assertEqual(options["start_utc"], "2026-05-16T16:38:18.331Z")
        self.assertEqual(options["second_start_utc"], "2026-05-16T17:19:46.927Z")
        self.assertEqual(options["published_reference"], (37.663202, -121.781868))
        self.assertIsNone(options["tracks"])

    def test_existing_downloads_are_checked_before_reuse(self):
        example.stage(self.output)
        (self.output / self.clips[0][0]).write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            example.stage(self.output)

    def test_corrupt_second_wav_leaves_directory_ready_for_retry(self):
        name, digest, frames = self.clips[1]
        self.clips[1] = (name, "0" * 64, frames)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            example.example_inputs(self.output)
        self.assertEqual(list(self.output.iterdir()), [])
        self.clips[1] = (name, digest, frames)
        self.assertTrue(example.example_inputs(self.output)["second_audio"].is_file())

    def test_rejects_incorrect_format_even_when_hash_matches(self):
        name, digest, frames = self.clips[0]
        self.clips[0] = (name, digest, frames + 1)
        with self.assertRaisesRegex(ValueError, "WAV format"):
            example.example_inputs(self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_broken_connection_allows_retry(self):
        self.requests.side_effect = IncompleteRead(b"part")
        with self.assertRaisesRegex(ValueError, "Retry the example"):
            example.example_inputs(self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_no_network_or_writes_for_occupied_folder(self):
        self.output.mkdir()
        sentinel = self.output / "notes"
        sentinel.write_text("untouched")
        with self.assertRaisesRegex(ValueError, "new or empty"):
            example.example_inputs(self.output)
        self.assertEqual([sentinel], list(self.output.iterdir()))
        self.assertEqual(sentinel.read_text(), "untouched")
        self.requests.assert_not_called()

    def test_stops_if_server_ignores_ranges_or_download_exceeds_limit(self):
        with patch.object(example, "TRANSFER_LIMIT", 4), self.assertRaisesRegex(ValueError, "cap"):
            example.example_inputs(self.output)
        self.assertEqual(self.requests.call_count, 1)
        self.requests.side_effect = None
        self.requests.return_value = BytesIO(self.payload)
        self.requests.return_value.headers = {}
        self.requests.return_value.status = 200
        with self.assertRaisesRegex(ValueError, "bounded byte range"):
            example.example_inputs(self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_example_uses_normal_search_with_no_reference_point(self):
        stdout = StringIO()
        options = ["program", "example", "--weather", "auto", "--workers", "1",
                   "--output", str(self.output), "--json"]
        result = {"status": "abstained"}
        with patch("sys.argv", options), patch("aircraft_doppler.intake.locate_recording",
                                               return_value=result) as search:
            with redirect_stdout(stdout), redirect_stderr(StringIO()):
                self.assertEqual(cli.main(), 2)
        self.assertEqual(json.loads(stdout.getvalue()), result)
        args = search.call_args.kwargs
        self.assertNotIn("published_reference", args)
        self.assertIsNone(args["tracks"])
        self.assertIs(args["save_tracks"], True)
        self.assertEqual(args["weather"], "auto")
        self.assertEqual(args["workers"], 1)
        self.assertEqual(args["output"], self.output / "result")
        self.assertEqual(args["start_utc"], "2026-05-17T22:03:02.336Z")
        self.assertEqual(args["second_start_utc"], "2026-05-17T22:20:09.578Z")
        self.assertTrue(args["audio"].exists() and args["second_audio"].exists())


if __name__ == "__main__":
    unittest.main()
