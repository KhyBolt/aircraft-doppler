# Can the solver locate a recorder it hasn’t seen?

A location counts only if the normal `locate` command returns `supported_under_model`. We score the published point after inference. A withheld fit, a partial search and a missing flight never count as hits. All distances below are horizontal.

## Recording tests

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

## Reproducible waveform tests

Run from the repository root after installation. This needs no network or audio downloads.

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

1. Track falling tones and related overtones against the surrounding sound. A long recording is analyzed in overlapping windows. The system considers up to four distinct passes.
2. Estimate flight motion from positions, heights and consistent velocity reports. Account for sound travel time. A weather file supplies a height-dependent approximation to the mean temperature and wind along the path.
3. Compare pairs of distinct planes at one recorder position and shared clock offset. Evaluate the clock every eighth of a second where both tracks cover the traces. Sample the area first at 500 m and refine competing regions at 100 m and 25 m. The search does not test every point in the square.
4. Fit on part of each pitch trace and predict separate four-second blocks left out of the fit. The initial audio detector has seen the whole waveform, so these checks test the physical fit, not independent audio discovery.
5. Reject a result when competing flights or locations score similarly, the fit is incomplete or touches the search boundary, the pitch residuals stay too large, or alternate timing, source pitch or sound-speed assumptions undermine the match.

A search grid interval is not an error radius. A strong fit can still be wrong when the clock jumps, a track is missing, the microphone moves or the assumed height is wrong. The examples do not establish a general ability to locate an arbitrary audio file.
