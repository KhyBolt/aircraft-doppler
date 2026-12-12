"""Checks for the optional conversion from terrain to ellipsoid height."""
from io import BytesIO
import json
from time import perf_counter
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from aircraft_doppler.elevation import fetch_height, geoid_offset_m


class GroundHeightTests(unittest.TestCase):
    def test_undulation_agrees_with_full_grid_in_both_hemispheres(self):
        # Metres from the original PROJ us_nga_egm08_25.tif grid.
        for lat, lon, separation in ((0, 0, 17.23), (37.69, -121.82, -32.00),
                                     (-27.47, 153.03, 41.35), (-90, 30, -30.15), (90, -5, 14.90)):
            with self.subTest(lat=lat):
                self.assertAlmostEqual(geoid_offset_m(lat, lon), separation, delta=.3)
        self.assertAlmostEqual(geoid_offset_m(0, 180), 21.28, delta=.1)
        self.assertAlmostEqual(geoid_offset_m(10, -180), geoid_offset_m(10, 180))

    def test_only_the_rounded_area_is_requested_and_height_uses_the_median(self):
        payload = {"elevation": [400, 125, 116, 119, 120]}
        with patch("aircraft_doppler.elevation.urlopen", return_value=BytesIO(json.dumps(payload).encode())) as get:
            result = fetch_height((37.69257, -121.82304, 0), 10, perf_counter()+10)
        get.assert_called_once()
        url = urlsplit(get.call_args.args[0])
        self.assertEqual((url.scheme, url.netloc), ("https", "api.open-meteo.com"))
        self.assertEqual(parse_qs(url.query), {
            "latitude": ["37.69,37.67,37.67,37.71,37.71"],
            "longitude": ["-121.82,-121.85,-121.79,-121.85,-121.79"],
        })
        self.assertLessEqual(get.call_args.kwargs["timeout"], 10)
        self.assertEqual(result["height_ellipsoid_m"], 88)
        self.assertIn("Copernicus", result["attribution"])

    def test_bad_heights_are_never_used(self):
        for samples in ([], [1]*6, [None]*5, ["120"]*5, [True]*5, [float("nan")]*5, [-9999]*5):
            raw = BytesIO(json.dumps({"elevation": samples}).encode())
            with self.subTest(values=samples), patch("aircraft_doppler.elevation.urlopen", return_value=raw):
                with self.assertRaisesRegex(ValueError, "invalid terrain"):
                    fetch_height((0, 0, 0), 10, perf_counter()+10)
        with patch("aircraft_doppler.elevation.urlopen") as get:
            with self.assertRaisesRegex(ValueError, "No time left"):
                fetch_height((0, 0, 0), 10, -1)
            get.assert_not_called()
            get.side_effect = HTTPError("", 429, "Too Many Requests", {}, None)
            with self.assertRaisesRegex(ValueError, "request limit"):
                fetch_height((0, 0, 0), 10, perf_counter()+5)
