"""Public archive contract tests. All network responses are controlled here."""
from datetime import datetime, timezone
from io import BytesIO
import json
import math
import re
from time import perf_counter
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np

from aircraft_doppler import archive
from aircraft_doppler.physics import geodetic_to_ecef


UTC = datetime(2024, 4, 7, tzinfo=timezone.utc).timestamp()
CENTER = (0., 0., 0.)


def parsed_limits(query):
    return [int(t) for t in re.findall(r"fromUnixTimestamp64Milli\((\d+), 'UTC'\)", query)]


def sample(offset=0, *, aircraft="abcdef", lon=0., altitude=4000., flags=0,
           db_flags=0, provider="adsb.lol", source="adsb_icao"):
    return [aircraft, str(round(1000*(UTC + offset))), 0.005, lon, altitude, flags,
            db_flags, provider, source]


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
        self.assertIn("data_source = 'adsb.lol' AND source = 'adsb_icao'", q)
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
