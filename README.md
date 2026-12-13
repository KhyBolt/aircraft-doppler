# Aircraft Doppler

Use the sound of two passing planes to estimate where an audio clip or video was recorded. Aircraft Doppler finds the flyovers, traces the change in engine pitch and matches both curves to public flight tracks. Your recording stays on your computer.

[Listen to the flyovers and follow the planes on the map](https://khybolt.github.io/doppler/) · [Download a release](https://github.com/KhyBolt/aircraft-doppler/releases)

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

1. **Choose one audio or video file** with two distinct flyovers recorded from the same spot. Use the original playback speed and leave about a minute of sound on either side of each pass. Only analyze recordings you have permission to use.
2. **Enter when the recording started**, including the time zone. Check any time suggested by the filename. The app reads the duration and finds the flyovers itself. You don’t need an end time, timestamps for the planes or flight numbers.
3. **Enter the approximate location** as latitude and longitude, for example `37.69, -121.82`. Leave height on `auto` for a noncommercial terrain lookup or enter the recorder’s height in metres above the WGS84 ellipsoid.
4. **Choose Analyze recording.** The app downloads flight history for the area and time, looks for positions that match both pitch curves, then opens a local report in your browser. It saves each run and the flight tracks in the **Aircraft Doppler** folder in your home directory.

The default search covers a **10 km square** centred on your coordinates and **80 seconds either side** of the start time. You can [adjust both on the command line](#analyze-a-recording). The public flight archive covers completed UTC days from 2023 onward. See [flight data and privacy](#flight-data-and-privacy) for what each lookup sends.

**Two separate clips?** Select the earlier file first and enter the start time of each clip. Use non-overlapping recordings from the same position and clock, with one flyover in each. Keep fractions of a second if you have them.

## Try two published phone recordings

The [Livermore replay](https://khybolt.github.io/doppler/) uses two clips recorded on the same phone 41 minutes apart. This was the closest match in the phone tests, **8.3 m** from the reported position. Across the estimates returned at two sites using the default settings, the median error was **105 m**.

```sh
python -m aircraft_doppler example --showcase --output runs/phone
```

Open **`runs/phone/result/result-map.html`**. The example downloads and verifies two [WAVs recorded by Praveen Pathak](https://doi.org/10.5281/zenodo.24075029), fetches flight history and runs the same search as the app. It adds the study’s phone position to the map after the search for comparison. The original WAVs and credits are in `runs/phone/audio`.

<details>
<summary>Repeat the example offline</summary>

Run this from the same directory using the saved files. The reference point is optional and omitted here.

```sh
python -m aircraft_doppler locate --audio runs/phone/audio/N3012N_R40_2026-05-16T16-38-18.331Z.wav --second-audio runs/phone/audio/N7RR_R30_2026-05-16T17-19-46.927Z.wav --start-utc 2026-05-16T16:38:18.331Z --second-start-utc 2026-05-16T17:19:46.927Z --area-center 37.693388889 -121.820361111 90 --tracks runs/phone/result/tracks.csv --output runs/replay
```

The original May 17 example is still available with `python -m aircraft_doppler example --weather auto --output runs/may17`. The [earlier full-day search](benchmarks/livermore-replay.md) used that pair and a different method.

</details>

## Analyze a recording

For a single file, replace the filename, start time, latitude, longitude and height in this command. Use a fresh output folder for each run.

```sh
python -m aircraft_doppler locate --audio recording.mp4 --start-utc 2026-06-01T14:00:00Z --area-center 40.00 -105.25 1600 --save-tracks --output runs/local
```

| Setting | How to change it |
| --- | --- |
| Search area | `--area-width-km 20` searches a square 20 km across. The width can be 1–30 km. |
| Start time uncertainty | `--time-radius-s 120` searches two minutes before and after the supplied start. The range is 1–3,600 seconds each way. |
| Search time | `--max-seconds 540` allows nine minutes for a wider search. The default is two minutes. |
| Recorder height | Use `--area-center 40.00 -105.25 auto` with your coordinates for a noncommercial terrain lookup. |
| Second clip | Add `--second-audio later.wav` and either `--second-start-utc 2026-06-01T14:12:30Z` or `--clip-gap-s 750` for the seconds between file starts. |
| Stereo | The app starts with the left channel and checks the right if it needs another pass. Use `--channel 0` or `--channel 1` to select just one. |
| Weather | Add `--weather auto` to include historical wind and temperature from Open-Meteo for noncommercial use. |

## Reading the result

Open `runs/local/result-map.html` to inspect the flight paths and the estimated position. The search checks that both flyovers agree on one location and one clock offset. The estimate depends on the available flight tracks, recorder height and sound travel model.

For scripts, exit code 0 means `inference.json` contains `"status": "supported_under_model"` and `estimated_lat_lon`. Exit code 2 means there’s no supported position. Check `abstention_reasons` for the details. Use `--json` or redirect stdout for the full report.

## Flight data and privacy

The audio stays on your computer. Once the app finds a pitch curve, it expands the search area and time window to allow for distant aircraft and sound travel. It sends that region and UTC interval to [ClickHouse’s public adsb.lol index](https://github.com/ClickHouse/adsb.exposed#data-source). Use completed UTC days from 2023 onward and at most 30 hours including padding. For spans over an hour, the downloader skips long gaps between clips and keeps a few minutes around each. `--save-tracks` keeps the filtered flight segments in `tracks.csv` for reuse. The map starts offline. Turning on USGS tiles requests the displayed area in your browser.

For noncommercial use, `--weather auto` adds historical wind and temperature from [Open-Meteo](https://open-meteo.com/en/docs/historical-forecast-api) and saves `weather.json`. This shares the center rounded to two decimal places and UTC dates with that service. Otherwise the model uses still air at 343 m/s. If the connection times out or drops, the tool retries once within the time limit. If the requested profile is still unavailable, the estimate stops.

The optional `auto` height sends five approximate points rounded to two decimals to [Open-Meteo](https://open-meteo.com/en/docs/elevation-api). It takes the median terrain height and converts it to the WGS84 ellipsoid. This uses one height for the whole square. Prefer a known recorder height on hills or above ground level. See the [height tests](benchmarks/field-audit.md#what-if-i-dont-know-the-height) for a comparison.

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
