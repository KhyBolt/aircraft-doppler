"""Public archive contract tests. All network responses are controlled here."""
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
import re
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np

from aircraft_doppler import archive
from aircraft_doppler.io import load_tracks
from aircraft_doppler.physics import geodetic_to_ecef


UTC = datetime(2024, 4, 7, tzinfo=timezone.utc).timestamp()
CENTER = (0., 0., 0.)


def parsed_limits(query):
    return [int(t) for t in re.findall(r"fromUnixTimestamp64Milli\((\d+), 'UTC'\)", query)]


def sample(offset=0, *, aircraft="abcdef", lon=0., altitude=4000., flags=0,
           db_flags=0, provider="adsb.lol", source="adsb_icao", motion=(None, None, None)):
    return [aircraft, str(round(1000*(UTC + offset))), 0.005, lon, altitude, flags,
            db_flags, provider, source, *motion]


def response(rows, **payload):
    return BytesIO(json.dumps({"data": rows, "rows": len(rows), **payload}).encode())


class ArchiveTests(unittest.TestCase):
    def fetch(self, *, start=UTC, end=UTC + 180, area=CENTER, deadline=None):
        return archive.fetch_regional_tracks(area, 10, start, end, deadline=deadline)

    def test_real_query_contract_is_historical_source_filtered_and_has_no_file_data(self):
        rows = [sample(i*4, lon=i*.002) for i in range(6)]
        with patch.object(archive, "urlopen", return_value=response(rows)) as urlopen:
            tracks, audit = self.fetch()
        urlopen.assert_called_once()
        request = urlparse(urlopen.call_args.args[0])
        params = parse_qs(request.query)
        self.assertEqual(request.hostname, "kvzqttvc2n.eu-west-1.aws.clickhouse-staging.com")
        self.assertEqual(set(params), {"user", "query", "wait_end_of_query"})
        self.assertEqual(params["user"], ["website"])
        q, = params["query"]
        self.assertEqual(parsed_limits(q), [int(UTC*1000), int((UTC + 180)*1000)])
        self.assertIn("date = toDate('2024-04-07')", q)
        self.assertIn("FROM planes_mercator ", q)
        self.assertIn("data_source IN ('adsb.lol', '') AND source = 'adsb_icao'", q)
        self.assertIn("bitAnd(dbFlags, 13) = 0", q)
        self.assertIn("mortonEncode", q)
        self.assertIn(" geometric_altitude,", q)
        self.assertNotIn(" altitude,", q)
        self.assertEqual([track.t.tolist() for track in tracks], [[UTC + 4*i for i in range(6)]])
        self.assertNotIn("abcdef", tracks[0].flight_id)
        self.assertTrue(tracks[0].flight_id.startswith(tracks[0].aircraft_id + "-"))
        self.assertEqual(audit["height_datum"], "WGS84 ellipsoid")
        self.assertEqual(audit["interval_utc"], ["2024-04-07T00:00:00+00:00", "2024-04-07T00:03:00+00:00"])
        np.testing.assert_allclose(tracks[0].xyz[0], geodetic_to_ecef(.005, 0, 1219.2))

    def test_legacy_unlabelled_rows_only_on_unambiguous_archive_days(self):
        # The original index combined adsb.lol and monthly first-day samples.
        for day, allowed in (("2024-04-07", True), ("2023-11-30", True),
                             ("2024-04-01", False), ("2024-04-21", False),
                             ("2026-05-17", False)):
            start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
            rows = [sample(start - UTC + i, provider=provider, aircraft=icao, lon=i*.0002)
                    for provider, icao in (("", "aaaaaa"), ("adsb.lol", "bbbbbb"),
                                           ("adsbexchange", "cccccc"), ("airplanes.live", "dddddd"))
                    for i in range(0, 14, 2)]
            with self.subTest(day=day), patch.object(archive, "_fetch", return_value=rows) as fetch:
                tracks, audit = self.fetch(start=start, end=start+20)
                self.assertEqual(len(tracks), 2 if allowed else 1)
                self.assertEqual("IN ('adsb.lol', '')" in fetch.call_args.args[0], allowed)
                self.assertEqual(audit["legacy_untagged_rows"], 7 if allowed else 0)

    def test_splits_gaps_legs_and_conflicts_and_never_uses_missing_height(self):
        rows = ([sample(i, lon=.0003*i) for i in range(0, 13, 2)]
                + [sample(14, altitude=0), sample(14.5, altitude=None)]
                + [sample(i, lon=.0003*i, altitude=-25) for i in range(40, 53, 2)]
                + [sample(i, lon=.0003*i, flags=2 if i == 54 else 0) for i in range(54, 67, 2)]
                + [sample(68, lon=.021), sample(68, lon=.022)]
                + [sample(i, lon=.0003*i) for i in range(70, 83, 2)])
        # Out-of-range or sensitive observations are never usable.
        rows.extend(
            sample(i, aircraft="123456", lon=.0003*i, **options)
            for i in range(0, 9, 2)
            for options in ({"flags": 1}, {"db_flags": 1}, {"db_flags": 4}, {"db_flags": 8},
                            {"provider": "airplanes.live"}, {"source": "mlat"})
        )
        with patch.object(archive, "_fetch", return_value=rows[::-1] + [rows[0]]):
            tracks, audit = self.fetch()
        self.assertEqual([len(track.t) for track in tracks], [7, 7, 7, 7])
        self.assertEqual([int(track.t[0] - UTC) for track in tracks], [0, 40, 54, 70])
        self.assertEqual(len({track.aircraft_id for track in tracks}), 1)
        self.assertEqual(audit["conflicting_timestamps"], 1)
        self.assertEqual(audit["missing_geometry_samples"], 2)
        np.testing.assert_allclose(tracks[1].xyz[0], geodetic_to_ecef(.005, .012, -25*.3048))

    def test_rejects_non_subsonic_track_instead_of_aborting_other_aircraft(self):
        fast = [sample(i, aircraft="123456", lon=i*.1) for i in range(0, 9, 2)]
        typical = [sample(i, lon=i*.0003) for i in range(0, 9, 2)]
        too_short = [sample(0, aircraft="111111")]
        with patch.object(archive, "_fetch", return_value=fast + typical + too_short):
            tracks, audit = self.fetch()
        self.assertEqual(len(tracks), 1)
        self.assertEqual(audit["non_subsonic_segments"], 1)
        self.assertEqual(audit["short_segments"], 1)

    def test_sparse_height_steps_need_repeated_evidence_online_and_on_replay(self):
        for previous, current, accepted in [
            ([3850, 3950, 3950, 4050], 3950, True),
            ([3850, 3950, 3950, 4050], 3850, False),  # Two steps of disagreement
            ([3850, 3950, 3950, 4050], 3925, False),  # Different height grid
            ([3950, 3950, 3950, 4050], 3950, False),  # Only one prior change
            ([3850, 3950, 3975, 4050], 3950, False),
        ]:
            stamps = [0, 8, 16, 24, 41, 49, 57, 65]
            heights = previous + [current]*4
            rows = [sample(t, lon=140*1852/3600*t/111319.49, altitude=h, motion=(140., 90., 0.))
                    for t, h in zip(stamps, heights, strict=True)]
            with (self.subTest(heights=heights), tempfile.TemporaryDirectory() as folder,
                  patch.object(archive, "_fetch", return_value=rows)):
                path = Path(folder)/"regional.csv"
                tracks, audit = archive.fetch_regional_tracks(CENTER, 10, UTC, UTC+180, save_csv=path)
                self.assertEqual(len(tracks), 1 if accepted else 2)
                self.assertEqual(audit["motion_checked_intervals"], int(accepted))
                replay = load_tracks(path)
                self.assertEqual(len(replay), len(tracks))
                for original, replayed in zip(tracks, replay, strict=True):
                    np.testing.assert_array_equal(original.t, replayed.t)
                    np.testing.assert_allclose(original.xyz, replayed.xyz, atol=1.e-7)

    def test_fine_height_rounding_requires_evidence_and_replays_offline(self):
        # A 16 m horizontal discrepancy and 50 ft reported climb are
        # compatible with the speed reports only after accounting for
        # rounding. The next larger climb must still split the track.
        for before, after, connected in [(4975, 5025, True), (4975, 5050, False), (5000, 5050, False)]:
            rows = []
            for t in (0, 6, 12, 18, 37, 43, 49, 55):
                x = 140*1852/3600*t + (16. if t > 18 else 0.)
                height = 5000 if t < 18 else before if t == 18 else after
                rows.append(sample(t, lon=x/111319.49, altitude=height, motion=(140., 90., 0.)))
            with (self.subTest(before=before, after=after), tempfile.TemporaryDirectory() as folder,
                  patch.object(archive, "_fetch", return_value=rows)):
                path = Path(folder)/"area.csv"
                tracks, audit = archive.fetch_regional_tracks(CENTER, 10, UTC, UTC+180, save_csv=path)
                self.assertEqual(len(tracks), 1 if connected else 2)
                self.assertEqual(audit["motion_checked_intervals"], int(connected))
                saved = load_tracks(path)
                self.assertEqual(len(saved), len(tracks))
                self.assertEqual(sum(len(t.t) for t in saved), len(rows))
                for original, replay in zip(tracks, saved, strict=True):
                    np.testing.assert_array_equal(original.t, replay.t)
                    np.testing.assert_allclose(original.xyz, replay.xyz, atol=1.e-7)

    def test_sparse_samples_require_matching_velocity_at_both_endpoints(self):
        east = (140., 90., 0.)

        def row(t, **kwargs):
            return sample(t, lon=140*1852/3600*t/111319.49, **kwargs)

        for gap, extra, accepted in [
            (20., {"motion": east}, True),
            (20.01, {"motion": east}, False),
            (16., {}, False),
            (19., {"motion": (140., 270., 0.)}, False),
            (19., {"motion": (130., 90., 0.)}, False),
            (19., {"motion": east, "flags": 2}, False),
            (19., {"motion": east, "altitude": 4500.}, False),
        ]:
            rows = [row(t, motion=east) for t in (0, 4, 8, 12)]
            rows.append(row(12+gap, **extra))
            rows.extend(row(12+gap+t, motion=east) for t in (4, 8, 12))
            with self.subTest(gap=gap, extra=extra), patch.object(archive, "_fetch", return_value=rows):
                tracks, audit = self.fetch()
                self.assertEqual(len(tracks), 1 if accepted else 2)
                # Observations in the gap must never be fabricated.
                self.assertEqual(sum(len(track.t) for track in tracks), 8)
                self.assertEqual(audit["motion_checked_intervals"], int(accepted))
                self.assertEqual(len({t.aircraft_id for t in tracks}), 1)

    def test_reusable_download_retains_motion_checks_without_exposing_addresses(self):
        rows = [sample(t, lon=140*1852/3600*t/111319.49, motion=(140., 90., 0.))
                for t in range(0, 121, 20)]
        with tempfile.TemporaryDirectory() as folder, patch.object(archive, "_fetch", return_value=rows):
            dest = Path(folder) / "regional.csv"
            original, _ = archive.fetch_regional_tracks(CENTER, 10, UTC, UTC + 180, save_csv=dest)
            self.assertNotIn("abcdef", dest.read_text())
            replay, = load_tracks(dest)
            self.assertEqual(replay.aircraft_id, original[0].aircraft_id)
            np.testing.assert_allclose(replay.xyz, original[0].xyz, atol=1e-7)
            np.testing.assert_array_equal(replay.t, original[0].t)
            np.testing.assert_array_equal(replay.observed_velocity, original[0].observed_velocity)
            np.testing.assert_allclose(replay.observed_velocity[0], [0., 140*1852/3600, 0.], atol=.01)
            dest.write_text(dest.read_text().replace(",90.0,", ",270.0,"))
            with self.assertRaisesRegex(ValueError, "gap"):
                load_tracks(dest)
            with self.assertRaises(FileExistsError):
                archive.fetch_regional_tracks(CENTER, 10, UTC, UTC + 180, save_csv=dest)

    def test_midnight_and_dateline_coverage_and_empty_archive_receipt(self):
        with patch.object(archive, "_fetch", return_value=[]) as fetch:
            tracks, audit = self.fetch(start=UTC - 30.125, end=UTC + 60.25, area=(45., 179.9, 100))
        self.assertEqual(tracks, [])
        first, second = [call.args[0] for call in fetch.call_args_list]
        self.assertIn("date = toDate('2024-04-06')", first)
        self.assertIn("date = toDate('2024-04-07')", second)
        midnight = int(UTC * 1000)
        self.assertEqual(parsed_limits(first), [midnight - 30125, midnight])
        self.assertEqual(parsed_limits(second), [midnight, midnight + 60250])
        self.assertEqual(audit["empty_intervals"], 2)
        west, east = audit["spatial_bounds_west_south_east_north"]
        self.assertEqual(west[2], 180)
        self.assertEqual(east[0], -180)
        self.assertIn("lon BETWEEN -180.00000000", first)

    def test_truncation_bisects_window_and_never_returns_partial_rows(self):
        def simulated(query, _deadline):
            start, end = parsed_limits(query)
            if end - start > 90_000:
                raise archive._Truncated
            return []
        with patch.object(archive, "_fetch", side_effect=simulated) as fetch:
            tracks, audit = self.fetch()
        self.assertEqual(tracks, [])
        left = int(UTC * 1000)
        self.assertEqual([parsed_limits(c.args[0]) for c in fetch.call_args_list],
                         [[left, left + 180000], [left, left + 90000], [left + 90000, left + 180000]])
        self.assertEqual((audit["queries"], audit["complete_intervals"]), (3, 2))
        with patch.object(archive, "_fetch", side_effect=archive._Truncated):
            with self.assertRaisesRegex(archive.ArchiveError, "complete interval"):
                self.fetch(end=UTC + 40)

    def test_separated_windows_preserve_one_aircraft_and_skip_the_gap_on_replay(self):
        delay = 20 * 3600
        first = [sample(i*4, lon=i*.002) for i in range(6)]
        second = [sample(delay+i*4, lon=i*.002) for i in range(6)]
        gap = UTC+45.1252, UTC+delay-31.5004
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"tracks.csv"
            with patch.object(archive, "_fetch", side_effect=[first, second]) as fetch:
                live, audit = archive.fetch_regional_tracks(
                    CENTER, 10, UTC, UTC+delay+60, skip_interval=gap, save_csv=out)
            offline = load_tracks(out)
            self.assertEqual(audit["queries"], 2)
            self.assertEqual(audit["retained_aircraft"], 1)
            self.assertEqual(len(audit["queried_intervals_utc"]), 2)
            self.assertEqual([parsed_limits(c.args[0]) for c in fetch.call_args_list],
                             [[int(UTC*1000), math.ceil(gap[0]*1000)],
                              [math.floor(gap[1]*1000), int((UTC+delay+60)*1000)]])
            self.assertEqual(len(live), 2)
            self.assertNotEqual(live[0].flight_id, live[1].flight_id)
            self.assertEqual(live[0].aircraft_id, live[1].aircraft_id)
            for a, b in zip(live, offline, strict=True):
                self.assertEqual(a.flight_id, b.flight_id)
                self.assertEqual(a.aircraft_id, b.aircraft_id)
                np.testing.assert_array_equal(a.t, b.t)
                np.testing.assert_array_equal(a.xyz, b.xyz)

    def test_second_window_failure_cannot_leave_partial_history(self):
        rows = [sample(i*4, lon=i*.002) for i in range(6)]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"tracks.csv"
            with patch.object(archive, "_fetch", side_effect=[rows, archive.ArchiveTimeout("Timeout")]):
                with self.assertRaises(archive.ArchiveTimeout):
                    archive.fetch_regional_tracks(CENTER, 10, UTC, UTC+8000,
                                                  skip_interval=(UTC+60, UTC+7950), save_csv=out)
            self.assertFalse(out.exists())

    def test_gap_keeps_the_outer_limits_and_short_requests_intact(self):
        with patch.object(archive, "_fetch", return_value=[]) as fetch:
            with self.assertRaises(archive.ArchiveError):
                archive.fetch_regional_tracks(CENTER, 10, UTC, UTC+31*3600,
                                              skip_interval=(UTC+60, UTC+31*3600-60))
            for gap in ((UTC-1, UTC+30), (UTC+60, UTC+50), (UTC+40, math.nan)):
                with self.assertRaises(archive.ArchiveError):
                    archive.fetch_regional_tracks(CENTER, 10, UTC, UTC+6000, skip_interval=gap)
            fetch.assert_not_called()
            _, audit = archive.fetch_regional_tracks(CENTER, 10, UTC, UTC+2400,
                                                     skip_interval=(UTC+240, UTC+2100))
            fetch.assert_called_once()
            self.assertEqual(audit["queried_intervals_utc"], [audit["interval_utc"]])

    def test_transport_limits_and_useful_errors(self):
        checks = [(b'{"data": [', "invalid or incomplete JSON"),
                  (b'{"rows": 2, "data":[]}', "incomplete response"),
                  (b'{"rows": 0, "data":[], "exception":"unavailable"}', "query error")]
        for payload, error in checks:
            with self.subTest(payload=payload), patch.object(archive, "urlopen", return_value=BytesIO(payload)):
                with self.assertRaisesRegex(archive.ArchiveError, error):
                    archive._fetch("SELECT 1", None)
        with patch.object(archive, "_ROW_LIMIT", 1), patch.object(archive, "urlopen", return_value=response([sample()])):
            with self.assertRaises(archive._Truncated):
                archive._fetch("SELECT 1", None)
        with patch.object(archive, "_MAX_BYTES", 2), patch.object(archive, "urlopen", return_value=response([])):
            with self.assertRaises(archive._Truncated):
                archive._fetch("SELECT 1", None)
        with patch.object(archive, "urlopen", side_effect=URLError(TimeoutError())):
            with self.assertRaisesRegex(archive.ArchiveTimeout, "did not respond"):
                archive._fetch("SELECT 1", None)
        too_many = HTTPError(archive._ENDPOINT, 429, "Too Many Requests", {}, BytesIO())
        with patch.object(archive, "urlopen", side_effect=too_many) as urlopen:
            with self.assertRaisesRegex(archive.ArchiveError, "HTTP 429"):
                archive._fetch("SELECT 1", None)
        urlopen.assert_called_once()

    def test_date_area_and_deadline_boundaries_before_requests(self):
        with patch.object(archive, "_fetch") as fetch:
            for options, error in (({"area": (86, 0, 0)}, "polar"),
                                   ({"area": (0, math.inf, 0)}, "coordinates"),
                                   ({"start": 0}, "completed UTC day"),
                                   ({"start": UTC + 180}, "finite UTC start and end"),
                                   ({"end": UTC + 32*3600}, "limited to 30 hours"),
                                   ({"deadline": perf_counter() - 1}, "time budget")):
                with self.subTest(options=options), self.assertRaisesRegex(archive.ArchiveError, error):
                    self.fetch(**options)
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
