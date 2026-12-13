# Aircraft Doppler

Estimate where a phone or camera was recording from the sound of two passing planes. Choose a local audio or video file, enter the approximate time and area, and the app downloads the relevant flight history. Your recording stays on your computer.

[Hear the two Livermore flyovers](https://khybolt.github.io/doppler/) · [Check the field results](benchmarks/field-audit.md) · [Download a release](https://github.com/KhyBolt/aircraft-doppler/releases)

## Install

Use Python 3.12 in a fresh environment. The package includes a desktop file picker, command line, offline result map and an FFmpeg fallback for common media formats. You don’t need an API key or a flight database.

```sh
python -m pip install https://github.com/KhyBolt/aircraft-doppler/archive/refs/heads/main.zip
python -m aircraft_doppler app
```

Choose **Try the example** to reproduce the portfolio result. To update, add `--upgrade` to the install command. Run `python -m aircraft_doppler --version` outside any old checkout to check which version you’re using.

<details>
<summary>First time using Python? Start here.</summary>

Install [Python 3.12](https://www.python.org/downloads/) with Tk support. Open a terminal in a folder you can write to. These commands keep the installation in its own folder. On subsequent runs use only the last line.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install https://github.com/KhyBolt/aircraft-doppler/archive/refs/heads/main.zip
.\.venv\Scripts\python.exe -m aircraft_doppler app
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install https://github.com/KhyBolt/aircraft-doppler/archive/refs/heads/main.zip
.venv/bin/python -m aircraft_doppler app
```

If your Python has no Tk support, use your distribution’s Tk package or the [command line](#analyze-a-recording). From a checkout, install the tested versions with `python -m pip install -c requirements-verified.txt .`.

</details>

## Try your own recording

1. Choose a recording you have permission to analyze. Look for two distinct planes flying past a stationary recorder. Keep about a minute either side of each pass. You can also choose two clips from the same spot.
2. Enter the time of the **first audio sample** in each file, including the time zone. Check any time suggested from the filename. Keep the original timing and playback speed.
3. Paste an approximate latitude and longitude, for example `37.69, -121.82`. The default search covers a 10 km square and ±80 seconds. Leave height on `auto` for a noncommercial terrain lookup or enter the height in metres above the WGS84 ellipsoid.
4. Choose **Analyze recording**. A local report opens in your browser. The desktop app saves separate runs in the **Aircraft Doppler** folder in your home directory. It also saves the flight tracks for [offline replay](#flight-data-and-privacy).

The public archive needs a completed UTC day from 2023 onward. Check [which requests leave your computer](#flight-data-and-privacy) before using sensitive material.

## How often does it work?

The solver can decline to give a location. A single audible aircraft, missing flight reports, engine changes or a cut between passes can leave several plausible answers. Overlapping traffic near airports is especially difficult. Even a convincing fit can [match the wrong plane](benchmarks/flight-checks.md#what-happens-when-engine-pitch-changes).

| Repeat test | Locations returned | Within 150 m | Median error for returned locations |
| --- | ---: | ---: | ---: |
| Phone pairs, default | 12 of 53 | 8 | 105 m |
| Phone pairs, weather | 19 of 53 | 16 | 74 m |
| Half-hour outdoor recordings, default | 3 of 20 | 1 | 154 m |
| Half-hour outdoor recordings, weather | 4 of 20 | 3 | 90 m |

The 53 pairs reuse recordings from just two sites. The [measurements](benchmarks/field-audit.md) use saved flight histories and horizontal distance from the published recorder positions. Treat an estimate as a lead. Check it independently.

## Try two published phone recordings

```sh
python -m aircraft_doppler example --showcase --output runs/phone
```

Open **`runs/phone/result/result-map.html`**. This downloads and verifies two [WAVs recorded by Praveen Pathak](https://doi.org/10.5281/zenodo.24075029), fetches the surrounding flight history and runs the normal search. It adds the study’s phone position to the finished map for comparison. The original WAVs and credits are in `runs/phone/audio`.

Our estimate was **8.3 m** from the published position. We chose this pair because it was the closest of the 53 default runs. The reference position has no independent survey bound. The public data can change.

**Keep the originals if you can.** With the same flight history and timestamps, [MP4 copies of this pair](benchmarks/field-audit.md#what-survives-compression) gave a 53 m error. The app found both flyovers in the MP3 copies but withheld the location.

<details>
<summary>Repeat the example offline</summary>

Run this from the same directory using the saved files. The reference point is optional and omitted here.

```sh
python -m aircraft_doppler locate --audio runs/phone/audio/N3012N_R40_2026-05-16T16-38-18.331Z.wav --second-audio runs/phone/audio/N7RR_R30_2026-05-16T17-19-46.927Z.wav --start-utc 2026-05-16T16:38:18.331Z --second-start-utc 2026-05-16T17:19:46.927Z --area-center 37.693388889 -121.820361111 90 --tracks runs/phone/result/tracks.csv --output runs/replay
```

The original May 17 example is still available with `python -m aircraft_doppler example --weather auto --output runs/may17`. The [earlier full-day search](benchmarks/livermore-replay.md) used that pair and a different method.

</details>

## Analyze a recording

For a script or a machine without a desktop, use the same solver from the command line.

```sh
python -m aircraft_doppler locate --audio recording.mp4 --start-utc 2026-06-01T14:00:00Z --area-center 40.00 -105.25 1600 --save-tracks --output runs/local
```

1. Replace the filename and the time of the **first audio sample**. Include the time zone. The default search goes 80 seconds either side. Use `--time-radius-s 120` for two minutes.
2. Replace the three area values with the center latitude, longitude and estimated recorder height in metres above the WGS84 ellipsoid. If you don’t know the height, use `--area-center 40.00 -105.25 auto` with your own coordinates for a noncommercial [terrain lookup](#flight-data-and-privacy). The default square is 10 km wide. Use `--area-width-km 20` if needed. Larger searches can take longer than the default two minutes. `--max-seconds 540` allows up to nine minutes of search time.
3. If you have a noncommercial use and are comfortable sharing an approximate location and dates with Open-Meteo, add `--weather auto`. Historical weather helped on [real phone recordings](benchmarks/field-audit.md) and [simulated windy passes](benchmarks/flight-checks.md#how-much-does-weather-matter).
4. Open `result-map.html` in the new output folder. Use a fresh folder for each run.

**Two files from the same spot?** The solver uses one pass from each. If one file already contains two flyovers, [try that file on its own](benchmarks/field-audit.md#can-two-useful-passes-be-in-the-same-short-clip). For a pair, supply the earlier file first. Add `--second-audio later.wav --second-start-utc 2026-06-01T14:12:30Z` or give the time between file starts with `--second-audio later.wav --clip-gap-s 750`. The clips must be disjoint and share the same clock error. Keep fractions of a second if you have them. A five-second mistake in the gap moved test estimates by 144–536 m.

**Stereo recording?** The solver listens to the left channel first. If it needs another usable pass, it checks the right channel too. It can use one flight from each channel. Add `--channel 0` or `--channel 1` to use just one side.

## Reading the result

Open `runs/local/result-map.html`. A supported estimate is conditional on the flights in the archive, the supplied area and height, and the model of sound travel. An unverified fit is for diagnosis only. It can be kilometres off.

The command exits with 0 when `inference.json` has `"status": "supported_under_model"` and an `estimated_lat_lon`. Otherwise it exits with 2. Check `abstention_reasons` for an incomplete search, missing history, conflicting flights or a poor match to the audio. The terminal shows a short summary. Use `--json` or redirect stdout for the full report.

## Flight data and privacy

The audio stays on your computer. When there is a pitch trace to check, the tool sends the padded region and UTC interval to [ClickHouse’s public adsb.lol index](https://github.com/ClickHouse/adsb.exposed#data-source). Use completed UTC days from 2023 onward and at most 30 hours including padding. For spans over an hour, the downloader skips long gaps between clips and keeps a few minutes around each. Some areas, dates and aircraft have no usable tracks. `--save-tracks` keeps the filtered flight segments in `tracks.csv` for reuse. The map starts offline. Turning on USGS tiles requests the displayed area in your browser.

For noncommercial use, `--weather auto` adds historical wind and temperature from [Open-Meteo](https://open-meteo.com/en/docs/historical-forecast-api) and saves `weather.json`. This shares the center rounded to two decimal places and UTC dates with that service. Otherwise the model uses still air at 343 m/s. Weather can help or hurt. If the connection times out or drops, the tool retries once within the time limit. If the requested profile is still unavailable, the estimate stops.

The optional `auto` height sends five approximate points rounded to two decimals to [Open-Meteo](https://open-meteo.com/en/docs/elevation-api). It takes the median terrain height and converts it to the WGS84 ellipsoid. This uses one height for the whole square. Prefer a known recorder height on hills or above ground level. The [height tests](benchmarks/field-audit.md#what-if-i-dont-know-the-height) show how much the approximation can miss by.

To repeat a run **offline**, replace `--save-tracks` with `--tracks runs/local/tracks.csv`, use a new output folder and, if applicable, replace `--weather auto` with `--weather runs/local/weather.json`. If you used automatic height, replace `auto` with the number in `terrain.height_ellipsoid_m` in `inference.json`. Use the same area and time window. Keep the output folder private if it contains sensitive locations, times or nearby tracks.

<details>
<summary>Using a different flight catalogue</summary>

Supply a CSV with columns `flight_id,time_s,latitude,longitude,altitude_ellipsoid_m`. Times are Unix UTC seconds. Use WGS84 coordinates and ellipsoid metres. Include extra time for sound travel and clock uncertainty. Give each continuous segment its own `flight_id` and add a common `aircraft_id` for segments of one plane. Split gaps over 15 seconds. The built-in exporter may retain intervals up to 20 seconds when speed, direction, climb rate and displacement agree at both ends. Leave its extra columns in place.

</details>

[Source credits and data rights](RIGHTS.md)

<a name="replay-the-synthetic-benchmark"></a>

<details>
<summary>Developer references</summary>

Run the bundled example with `python demo_replay.py --output runs/demo` (choose an empty directory). Run the offline test suite with `python -m unittest discover -s tests`. Set `LIVERMORE_AUDIO_DIR` to the two original May 17 WAVs to include the study-audio check.

[Similar flights, weather and timing errors](benchmarks/flight-checks.md) · [Outdoor and phone recordings](benchmarks/field-audit.md) · [Earlier field and waveform tests](benchmarks/field-validation.md)

[Bundled test replay](demo_replay.py) · [Generated inputs](example/) · [Saved result](evidence/summary.json) · [Control scorecard](evidence/scorecard.csv)

[Eclipse Soundscapes field protocol](benchmarks/eclipse-505-protocol.md) · [Archived Livermore input receipts](benchmarks/livermore-inputs.md)

### Related implementations

[DopplerTrack](https://github.com/mjshiggins/dopplertrack) · [doppler-locate](https://github.com/digitalis-p/doppler-locate) · [dopplerprint](https://github.com/Hexay/dopplerprint) · [AircraftWitness](https://github.com/nyu-kr/aircraftwitness) · [doppler-locator](https://github.com/Cobez02/doppler-locator/tree/438c1b77699a6f4f8c49d0d1227dc6224c8fea61) · [DOPPLERGEIST](https://github.com/1337isnot1337/DOPPLERGEIST/tree/a033f83574a450cb1837bf7c5acfa8b6550634cc)

</details>
