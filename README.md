# Aircraft Audio Geolocation

Where was a recording made? If the microphone stayed in one spot and caught two aircraft flying past, the change in pitch can help narrow it down. Give the tool a rough area and start time. It finds the flyovers in the audio and downloads nearby flight history automatically.

**This is an experiment.** In a [repeat test on 20 outdoor recordings](benchmarks/field-audit.md), the solver returned four locations with default settings and four with weather. With weather, those locations were 39–208 m from the published points. All six recordings near airports went unanswered. [Similar flights and incorrect timing](benchmarks/flight-checks.md) can still put a location kilometres away.

## Install

Use Python 3.12. In a new virtual environment, install directly from GitHub with

```sh
python -m pip install "aircraft-doppler-reconstruction[media] @ https://github.com/KhyBolt/aircraft-doppler/archive/refs/heads/main.zip"
```

This installs the solver and an FFmpeg fallback for common audio and video formats. There’s no flight database to set up or API key to enter. The first analysis downloads the regional tracks it needs.

To update an existing install, rerun the command with `--upgrade`. Check it with `aircraft-doppler --version`. If you have an older checkout, run the commands below outside that folder so Python uses the installed copy. Each new `inference.json` records the version that produced it.

<details>
<summary>Creating an environment or installing from a checkout</summary>

Run `python -m venv .venv` once. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. If you already have the repository, use the tested dependency versions from its root in place of the GitHub install above.

```sh
python -m pip install -c requirements-verified.txt ".[media]"
```

PCM WAV works with the base install (`"."`).

</details>

## Try two published phone recordings

```sh
python -m aircraft_doppler example --weather auto --output runs/phone
```

Open **`runs/phone/result/result-map.html`**. This command downloads and checks two [original phone recordings](benchmarks/livermore-inputs.md) from Zenodo, then runs the normal search in a 10 km square with ±80 seconds of clock uncertainty. The WAVs and their credits go in `runs/phone/audio`. The map, flight history, weather and checks go in `runs/phone/result`.

We got a point about 74 m from the [study phone](https://khybolt.github.io/doppler/#livermore) using two pitch traces and 145 flight segments. The public data can change. Omit `--weather auto` to skip the noncommercial Open-Meteo request. Our still-air result was 313 m away.

<details>
<summary>Replay the example offline</summary>

Use the files saved above. The long version also shows how to supply two clips and their exact start times.

```sh
python -m aircraft_doppler locate --audio runs/phone/audio/N9393T_R02_2026-05-17T22-03-02.336Z.wav --second-audio runs/phone/audio/N86LP_R01_2026-05-17T22-20-09.578Z.wav --start-utc 2026-05-17T22:03:02.336Z --second-start-utc 2026-05-17T22:20:09.578Z --area-center 37.693388889 -121.820361111 90 --weather runs/phone/result/weather.json --tracks runs/phone/result/tracks.csv --output runs/replay
```

The [full-day replay](benchmarks/livermore-replay.md) used a different search and ranked the right flights first out of 12,215 pairs.

</details>

## Analyze a recording

Choose a recording you have permission to analyze. Keep the original speed and timing. Look for two separate flyovers with steady engine tones. Keep a minute of audio on either side of each pass if you can. Near an airport, overlapping traffic, turns and engine power changes can make the same sound fit several locations.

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

Run the bundled example with `python demo_replay.py --output runs/demo` (choose an empty directory). Run the offline test suite with `python -m unittest discover -s tests`; set `LIVERMORE_AUDIO_DIR` to the two original WAVs to include the study-audio check.

[Similar flights, weather and timing errors](benchmarks/flight-checks.md) · [Outdoor and phone recordings](benchmarks/field-audit.md) · [Earlier field and waveform tests](benchmarks/field-validation.md)

[Bundled test replay](demo_replay.py) · [Generated inputs](example/) · [Saved result](evidence/summary.json) · [Control scorecard](evidence/scorecard.csv)

[Eclipse Soundscapes field protocol](benchmarks/eclipse-505-protocol.md) · [Archived Livermore input receipts](benchmarks/livermore-inputs.md)

### Related implementations

[DopplerTrack](https://github.com/mjshiggins/dopplertrack) · [doppler-locate](https://github.com/digitalis-p/doppler-locate) · [dopplerprint](https://github.com/Hexay/dopplerprint) · [AircraftWitness](https://github.com/nyu-kr/aircraftwitness) · [doppler-locator](https://github.com/Cobez02/doppler-locator/tree/438c1b77699a6f4f8c49d0d1227dc6224c8fea61) · [DOPPLERGEIST](https://github.com/1337isnot1337/DOPPLERGEIST/tree/a033f83574a450cb1837bf7c5acfa8b6550634cc)

</details>
