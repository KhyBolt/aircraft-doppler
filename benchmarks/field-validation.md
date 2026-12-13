# Can the solver locate a recorder it hasn’t seen?

A location counts only if the normal `locate` command returns `supported_under_model`. We score the published point after inference. A withheld fit, a partial search and a missing flight never count as hits. All distances below are horizontal.

See the [follow-up evaluation](field-audit.md) for the latest tests on new recordings, incorrect timing and missing flights.

## Earlier field-wide-v3 search

The `field-wide-v3` search returned five locations on 17 pairs of phone recordings with weather enabled. **Twelve pairs still produced no location.** For those five estimates the errors were 54, 58, 67, 101 and 164 m. Both selected paths in each pair had observations within 100 m of the publisher's independently supplied tracks. That check does not prove identity.

| Previously evaluated recordings | Default | With weather |
| --- | ---: | ---: |
| 17 phone pairs | 3 within 1 km | 5 within 1 km |
| 16 outdoor stations | 0 within 1 km | 1 within 1 km |
| Audio swapped among 13 stations | 0 locations | 0 locations |
| Start time moved two hours later at those 13 stations | 0 locations | 0 locations |

There were no other estimates or timeouts in these runs. Phone pairs with default settings had errors of 110, 162 and 306 m. The one successful outdoor search used about 32 seconds and finished 352 m from the published point. The two previously timed-out stations, 115 and 432, both finished within 57 seconds. Runs used four workers and saved flight data. Elapsed time depends on the computer and excludes downloading the data.

The recording groups and reference positions are described below. These are repeat measurements on known examples. The extra phone results both came from development dates. We reran the regional lookup to check the new treatment of heights reported in 100 ft steps.

### Waveform checks

Across the first 20 seeds and 50 additional seeds, the v3 search found two traces in 419 of 420 recordings with two flyovers. It returned 215 locations. All 215 identified the right pair, 211 were within 150 m and the largest error was 219 m. The median was 20 m among the returned locations. **All 70 recordings with sustained changes in engine pitch went unanswered.**

| Search | Correct flights within 150 m | Returned locations on negative controls |
| --- | ---: | ---: |
| [First field revision](https://github.com/KhyBolt/aircraft-doppler/tree/5058c89) | 216/420 | 1/420 |
| [Field-wide-v3](https://github.com/KhyBolt/aircraft-doppler/tree/38f0619) | 211/420 | 0/420 |

The first revision accepted a recording with a 31-second cut and missed by 1.33 km. A broader check for inconsistent timing caught it. Checking alternatives also cost some correct answers. We used these cases to develop the checks. This table is a regression test and cannot predict the error rate in new recordings.

Reproduce the [first 240](../evidence/field-v3.csv), [additional 600](../evidence/field-expanded-v3.csv) and [seven longer cases](../evidence/field-wide-v3.csv) from a clean checkout of `38f0619`. The [earlier revision's additional cases](../evidence/field-expanded-v2.csv) use the same generated inputs.

```sh
python -m benchmarks.field_trials --jobs 4 --output runs/first.csv
python -m benchmarks.field_trials --jobs 4 --seeds 300 350 --output runs/additional.csv
python -m benchmarks.field_trials --jobs 2 --wide --output runs/long.csv
```

The long test maps the seven existing 27-minute scenes to WGS84 and uses the same `locate_recording` path as uploaded files. All four positions were within 12 m with the right flight pair. All three controls returned no position. The historical `benchmark-wide --profile guarded` command exercises a different search. It passed six of seven here, withholding the northwest case both before and after the changes.

### Stereo and background noise

We mixed simulated flyovers with background sound from the three development stations below. Each of 63 mixes ran as PCM WAV, MP3 or AAC in an M4A file. The 36 positive mixes contained two flights with matching tracks. The 27 controls had missing tracks, a time cut or no added aircraft.

| Test | Two traces in positive mixes | Both flights correct and within 150 m | Locations on controls |
| --- | ---: | ---: | ---: |
| Mono | 36/36 | 22/36 | 0/27 |
| Stereo, forced to channel 0 | 15/36 | 9/36 | 0/27 |
| Same stereo files, automatic channels | 36/36 | 23/36 | 0/27 |

The stereo cases deliberately included silence or noise on the left, one pass per side, duplicate channels and inverted polarity. These are stress tests. The difference depends on how often the first channel is unusable. The largest error among the 23 automatic estimates was 75 m. None of the other mixes returned a location. The unit tests include [a split recording and a duplicate pass](../tests/test_field_audio.py) that need no downloads.

## Recording tests for the first field revision

These compare [the original search](https://github.com/KhyBolt/aircraft-doppler/tree/b3be97b) and the first frozen `field-wide-v2` search. The third column of results adds hourly wind and temperature to that same search. Each cell gives the number of locations returned within 1 km, followed by errors for those locations. No other locations were returned in these groups.

| Input | Original | Updated | Updated with weather |
| --- | --- | --- | --- |
| 5 phone pairs on dates set aside | 0/5 | 1/5 · 162 m | 1/5 · 164 m |
| 12 phone pairs used in development | 0/12 | 1/12 · 306 m | 2/12 · 67 and 101 m |
| 13 outdoor stations set aside | 0/13 | 0/13 | 0/13 |
| 3 outdoor stations used in development | 0/3 | 0/3 | 0/3 |

The small error on the phone example says little about the chance of locating another recording. The phone test covers just two published recording points. The second test changes geography, microphones and background noise. At seven of the thirteen held-out stations the updated detector found at least two pitch traces. Five searches rejected the proposed match and two reached the deadline. The other six recordings had fewer than two traces.

We fixed the examples, clock bounds, scoring and split before running the held-back cases. The data and prior studies are public. This is a development evaluation with held-out inputs, not a blinded replication. We loaded the same regional flight reports offline, once per case. For the original solver we omitted motion columns and split all gaps over 15 seconds. This gives the original the benefit of historical records its older downloader could miss. The comparison uses the 120-second budget, one search process for the original and four for the update. Jobs shared a Windows workstation. Timeouts are machine-dependent. On the 17 phone pairs the original timed out seven times and the update finished all 17. On the 13 outdoor stations the counts were three and two respectively.

### Phone audio

Use the 40 raw WAVs in Praveen Pathak’s [Livermore v2 release](https://doi.org/10.5281/zenodo.24075029), archive MD5 `3f41bfd6ebaaddb86bdc50ae306c4093`. Exclude the recordings on May 9 and 16, 2026 from development. In each UTC date, order by recording start. Pair consecutive, non-overlapping files whose starts are at most an hour apart. Use each at most once. Reset at midnight. Use the center and height from the [README](../README.md), a 10 km square and ±80 seconds. Supply the actual interval between clip starts. The phone position, manually selected frequencies and the publisher’s tracks stay out of the search.

For an audio-only check, compare the first ranked pitch trace with the published frequency at the same times. Allow one fixed multiplier `i/j` for the whole trace, with both integers from 1 through 8, to account for different harmonics. Choose the multiplier by median fractional error. Require at least 40 overlapping observations over 20 seconds, at least 80% within 1%, and enough observations for training and three separate verification blocks.

| Audio-only check | Original | Updated |
| --- | ---: | ---: |
| Held-back dates | 3/14 | 9/14 |
| Development dates | 11/26 | 20/26 |
| Total | 14/40 | 29/40 |

One previously passing case, R22, missed this check. An exploratory multiplier of 10 aligned 96% of the samples. We kept the original scoring rule. A hit on this test measures the pitch track, not the final position.

For a separate coverage check after inference, we looked for a regional report within 100 m horizontally of each publisher-provided track interpolated at that report’s time. Five of the 34 passes had no such report. For all three released weather-assisted estimates, both selected flight paths had corresponding observations. This proximity check is weaker than a verified aircraft ID.

### Outdoor audio

Use [AircraftWitness’s public fresh-study rows](https://github.com/nyu-kr/aircraftwitness/blob/main/results/fresh_rows.csv). For each selected station use the earliest packet with zero clip offset and take the first 30 minutes of its named Eclipse Soundscapes WAV. Each search uses the packet time ±300 seconds, a 20 km square centered on the supplied box, and center elevation from USGS EPQS plus NOAA GEOID18 rounded to 10 m. The sites have flight activity near the start. An aircraft passing nearby does not guarantee an audible tone.

- Development stations were 120, 491 and 807.
- The held-back group was 12, 115, 138, 177, 231, 350, 432, 452, 457, 782, 913, 917 and 936.
- In a mismatch control we rotated audio within the ordered group 350, 782, 913, 936 and within the other nine stations in numerical order. Neither updated configuration released a position in 13 swaps. When we shifted the clock and flight data forward by two hours instead, neither configuration released a location in 13 attempts. Two shifted searches per configuration timed out.

Station 505 in Dayton was a separate, known example. With the [April 7 recording](eclipse-505-protocol.md), a 20 km square centered on 39.73, −84.20, a height of 190 m, ±300 seconds, automatic flight history and weather, the first 30 minutes gave an estimate about 19 m from the published point. The archive contributed 214 segments. This case was used during development.

## Waveform tests for the first field revision

To replay the older results use [revision 5058c89](https://github.com/KhyBolt/aircraft-doppler/tree/5058c89). This needs no network or audio downloads after installation.

```sh
python -m benchmarks.field_trials --jobs 4 --output runs/trials.csv
```

[The generator](field_trials.py) creates the waveform before invoking the recording pipeline. It computes sound arrival from continuous curved trajectories, writes a sparse WGS84 catalogue with randomly permuted flight labels, and passes the solver only the WAV, catalogue and search bounds. Each recording lasts 250 seconds. Each flyover has five distractors. The square is 3 km wide with a ±20 second clock search. The same 20 seeds (200–219) are paired across all conditions. These are 20 geometries, **not** 240 independent flight scenes.

A strict success requires the two correct flight labels in order and a position within 150 m. Every row includes all 20 trials. The weather cases vary sound speed and horizontal wind without supplying this information to the solver. Traffic also adds overlapping moving tones. The drift cases continuously change source pitch by 0.035 Hz/s in opposite directions.

| Condition | Original strict hits | Updated strict hits | Updated locations returned |
| --- | ---: | ---: | ---: |
| Single tone per aircraft | 7 | 16 | 16 |
| Energy moves between overtones | 1 | 15 | 15 |
| Road noise and a short interruption | 0 | 17 | 17 |
| Unmodelled weather | 0 | 5 | 6 |
| Changing engine pitch | 0 | 0 | 0 |
| Weather and overlapping traffic | 0 | 5 | 6 |
| Total | 8/120 | 58/120 | 60/120 |

The updated detector found two traces in 120/120 positive cases, up from 52/120. All 60 released positions used the correct pair. The median distance was 28 m and median absolute clock error was 0.23 s. The two misses at 150 m were 151 and 165 m away. Both versions released all eight original successes. On those eight common cases, median distance changed from 19 m to 24 m.

Neither version released a location on any of 120 negative controls. The six groups were duplicate displaced flight pairs, a missing true flight, a 31-second clock break between passes, only one pass, motor sounds, and background noise. Zero observed failures on these particular tests cannot establish a real-world false-positive rate.

Per-trial results are available for the [original](../evidence/field-original.csv) and [updated](../evidence/field-v2.csv) systems. Empty distance fields mean no location was returned.

## What the checks do

1. Track falling tones and related overtones against the surrounding sound. The detector analyzes overlapping windows of a long recording and considers up to six distinct passes. It favors traces with both an approach and a departure.
2. Estimate flight motion from positions, heights and consistent velocity reports. Check whether a likely late position shortens one leg and lengthens another. Use local acceleration estimates only where they agree with the measured positions and velocities. Account for sound travel time. A weather file supplies a height-dependent approximation to the mean temperature and wind along the path.
3. Compare distinct planes at one recorder position and clock offset. Test clock offsets every eighth of a second where both tracks cover the observations. Survey the area every 500 m, fit competing positions continuously and check nearby points at 25 m spacing. The search samples only part of the square.
4. Fit on part of each pitch trace. Set the tolerance from the short-term scatter of those training samples, then predict separate four-second blocks left out of the fit. The initial audio detector has seen the whole waveform, so these checks measure how well the physical fit predicts those blocks.
5. Reject a result when competing flights or locations score similarly, the fit is incomplete or touches the search boundary, the pitch residuals stay too large, or alternate timing, source pitch or sound-speed assumptions undermine the match.

A search grid interval is not an error radius. A strong fit can still be wrong when the clock jumps, a track is missing, the microphone moves or the assumed height is wrong. The examples do not establish a general ability to locate an arbitrary audio file.
