# How often does a real recording give a location?

Version 0.8.0 (solver v10) returned **three locations in 20 half-hour outdoor recordings** using still air and four with weather. The closest estimate on the [separate phone test](#which-phone-recordings-give-a-point) was 8.3 m from the reference. Some inputs had no usable flight history. Others gave two clear pitch traces but no reliable position.

## Twenty outdoor stations

| Search | Two or more pitch traces | Estimated locations | Error at each returned location | Timeouts |
| --- | ---: | ---: | --- | ---: |
| [Original](https://github.com/KhyBolt/aircraft-doppler/tree/b3be97b) | 7/20 | 0/20 | — | 3 |
| v3, default | 10/20 | 3/20 | 113, 154, 210 m | 0 |
| v3, with weather | 10/20 | 4/20 | 39, 63, 116, 219 m | 0 |
| v9, default | 11/20 | 4/20 | 113, 130, 154, 201 m | 0 |
| v9, with weather | 11/20 | 4/20 | 39, 63, 117, 208 m | 0 |
| v10, default | 11/20 | 3/20 | 113, 154, 202 m | 0 |
| v10, with weather | 11/20 | 4/20 | 39, 63, 117, 213 m | 0 |

All returned estimates came from the 14 stations farther than 10 km from a medium or large airport. Of the six closer stations, two produced multiple pitch traces in v3 and three in v9 and v10. None gave a location. The distance to the nearest [OurAirports](https://ourairports.com/data/) airport reference point is a rough measure of traffic. The small sample cannot establish an airport success rate.

With v3 we swapped recordings between stations, then ran a separate test shifting each search two hours later. Both weather settings gave zero locations in 40 mismatches each. No search timed out. We scored only the returned recorder positions. The individual aircraft identities and true clock offsets were unknown.

<details>
<summary>How we selected and scored the recordings</summary>

We used public [Eclipse Soundscapes recordings](https://zenodo.org/communities/eclipsesoundscapes) with published reference positions and the April 7–9, 2024 labels from [AircraftWitness](https://github.com/nyu-kr/aircraftwitness/releases/tag/v2-20261105T1126). We checked the label files against their release hashes. Sites from the [earlier tests](field-validation.md) were excluded. We chose recordings from flight reports before checking the audio. This favours nearby aircraft, which may still be inaudible.

For each site we took the first eligible recording by ID and its first 1,800 seconds. Eligibility required two distinct airborne aircraft at least 100 seconds apart. Closest approaches had to fall between 55 and 1,700 seconds, within 3.5 km in three dimensions. Both tracks needed geometric heights over 350 m above the site, ground speed of at least 40 m/s, at least six reports and no gap over 20 seconds.

We shuffled 38 stations using pandas seed 990811. The first 18 were available for development and the final 20 were held out. Among the 18 development stations the original found two traces in six, timed out once and gave no locations. V3 found two traces in nine and returned one position, 75 m away with weather. No default estimate or timeout occurred in this group.

Each run used a 10 km square with the center shifted independently by up to 4 km per axis (NumPy seed 91017), the estimated ellipsoid height at that center rounded to 10 m, and ±80 seconds around the device timestamp. We scored horizontal distance to the published position after inference. We used a 120-second search budget, one worker for the original and four for v3. Regional reports were saved locally and the older format omitted motion columns. Timeouts depend on the machine.

The [first field update](https://github.com/KhyBolt/aircraft-doppler/tree/5058c89) and [v3](https://github.com/KhyBolt/aircraft-doppler/tree/38f0619) returned the same held-out locations. The extra v4 checks can only withhold a previously accepted point. We reran the successful inputs and verified the same positions and flight choices. These recordings also informed v9. Its figures above are repeat measurements on the original 20 sites. On the other 18 development sites, v9 found two or more traces at ten sites and gave one location in still air (212 m error) and two with weather (75 and 217 m). None of the four sites near airports gave a location.

</details>

V10 used the same flight files for this comparison. On the 18 development sites it found at least two traces at ten sites and returned two positions in each setting (52 and 212 m in still air, 74 and 217 m with weather).

## Ten more outdoor sites

We chose ten new sites from the same public recordings before scoring v9. All ten continuous recordings yielded at least two traces. Only one gave a location with v9, a 375 m miss using weather. On the same flight files v10 withheld that point, giving zero estimates with or without weather.

We also took two four-minute excerpts per site. Eight pairs produced two traces. Neither version gave a point on the excerpts, on the same excerpts with a 31-second timing error, or when we swapped both excerpts with those from the next site. No run timed out.

Two **follow-up checks** succeeded after we examined the failures. With updated height rounding in the flight downloader, one continuous recording gave a point 107 m from the reference using still air. At a different site the clock offset fell outside ±80 s. With a ±120 s search and weather the estimate was 80 m away. Both repeated from fresh downloads and saved tracks. These checks used different settings selected after seeing the original results.

<details>
<summary>Selection and scoring</summary>

We required two distinct piston or turboprop aircraft in the first two hours of a continuous recording. Both had to be at least two minutes from the ends, 250 s or more apart, within 3.5 km of the recorder and over 250 m above it, with speeds of 40–140 m/s. Each needed five or more reports with no gap over 20 s. We required an absolute sine of at least 0.34 for the difference between the courses.

We took the earliest qualifying second pass, breaking ties by the shorter maximum slant distance, plus two minutes either side of the pair. We offset the center by up to 4 km per axis (seed 1300608), used a 10 km square, estimated terrain height and allowed 240 seconds per search. Two sites were near airports. Published positions were used for selection and scoring. The audible aircraft may differ from the ones used to choose the recordings.

</details>

## What happened at 12 more sites?

**No locations in this group.** We tested [v5](https://github.com/KhyBolt/aircraft-doppler/tree/144cbc6) at 12 previously unused stations from the same outdoor study. Six pairs included a jet. Four sites were within 10 km of a medium or large airport. Of the 12 half hours, seven produced at least two pitch traces. Six failed the pitch error check and one lacked enough usable sound for verification. With four minutes around each predicted pass, only four pairs produced two traces. Neither search returned a location in still air or with weather. No test timed out.

Flight labels tell us that aircraft passed nearby. They do not tell us which sounds the recorder picked up. After scoring, we checked for a plausible path near each labelled pass using the published recorder position. We found one in 20 of 24 cases. Only six sites had paths spanning 20 seconds either side of **both** passes. This check used approximate timing, range and speed, so a different nearby aircraft could count as a match.

We selected the first qualifying pair from the first hour, with different aircraft 250–1,560 seconds apart and two minutes of surrounding audio. We tested a half hour ending two minutes after the second pass, then two unedited four-minute excerpts. The search used the same width and time limits as above with new center shifts (seed 304882). Swapping whole recordings between sites or moving the second excerpt by 31 seconds gave zero locations in 24 mismatches per weather setting.

## Do two thirty-second clips work?

**No location in 23 tries.** Flight history covered all 23 searches. In four of the 18 main pairs we detected a pitch trace in just one file. The same happened in one of the five additional pairs. None had a trace in both clips. This happened before flight matching, so weather couldn't change the result.

We used 46 original 30-second WAV files from [Magaranth Rajkumar's Vireo Initiative archive](https://doi.org/10.5281/zenodo.21246876) at 18 recording stations in three Chicago-area preserves. Nearby stations sometimes heard the same flight. We chose the recordings from [AircraftWitness labels](https://github.com/nyu-kr/aircraftwitness/releases/tag/v2-20261105T1126) before inspecting their sound. Only one station was within 10 km of a medium or large airport.

<details>
<summary>Selection, data availability and checks</summary>

We selected two different fixed-wing aircraft per station, 90 seconds to 24 hours apart, using original timestamped filenames. Each had to pass within 5 km in three dimensions at a ground speed of 30–185 m/s, over 200 m above the site. We required geometric height, three or more airborne reports, no gap over 20 s and an absolute sine of the course difference of at least 0.34. Closest approach had to occur during the recording, with sound reaching the recorder at least eight seconds from either end assuming 343 m/s.

We minimized the larger of the two slant distances rounded to metres, then the smaller one, then the time between clips. Repeating the selection for propeller aircraft alone gave five different pairs.

For each station we shifted the center by up to 4 km along each axis with NumPy seed 3619471. We used a 10 km square, automatic height and ±80 seconds around the recorded start. The two files shared one clock. We checked ZIP member sizes and CRCs, then checked the audio hashes. Flight data came from 46 padded time windows with 291,858 rows and 4,273 usable segments in total. Reopening the saved CSVs reproduced the downloaded positions and timestamps exactly. Segments can recur across searches.

We ran each pair as recorded, with a 31-second error between starts and with recordings from a different preserve. We tried each setting with and without weather. Neither [v8](https://github.com/KhyBolt/aircraft-doppler/tree/aa18800) nor v9 returned a location or timed out. Zero answers here tell us about detection coverage. They give no estimate of position error.

We also screened 229 distinct pairs of 30-second files from those stations, using propeller aircraft within 6.5 km and an expected sound arrival at least four seconds from either end. There were 179 unique files, 27 already used above. V9 found a pitch trace in five. Just one had enough separate sections to fit and check a flight. No pair made it through this audio check. We did no position scoring on that screen.

</details>

## How much audio should I keep?

Keep the approach and departure. In a separate group of 30 stations we compared two short clips from each recorder with longer versions containing one extra minute on either side.

| Length of each clip | Pairs with two traces | Locations, default | Locations, with weather |
| --- | ---: | ---: | ---: |
| 55–60 seconds | 2/30 | 0/30 | 0/30 |
| Three continuous minutes | 22/28 | 1/28 (107 m) | 1/28 (124 m) |

Two sites lacked continuous adjacent minutes. Four of six airport-adjacent pairs in the longer test yielded two traces, but the only location was farther from an airport. Shifting the second file's start by 31 seconds gave zero estimates in 58 tests per setting.

We chose one pair per site from the same April labels, using two distinct propeller aircraft with different headings. The two clip starts were 110–3,600 seconds apart. We required at least ten seconds on each side of the expected closest approach, a slant range up to 3.5 km, speed of 40–140 m/s and height over 250 m. We favoured the smallest maximum range before listening. The wider test joined only clips with matching formats and exact chronological continuity. All timings were left intact.

## Can two useful passes be in the same short clip?

**Yes.** We chose nine more outdoor sites before listening and tested version 0.6.1. In one half hour, the search with weather found a location 69 m from the published point. Both useful pitch traces came from the last four minutes. When we tried that one excerpt by itself afterward, it gave a location 65 m away. This follow-up used the same recording and counts as one site.

The two-file command looks for one pass per file. Pairing the last four minutes with an earlier clip missed the location. Keep the original continuous audio if you have it.

| Input to [0.6.1](https://github.com/KhyBolt/aircraft-doppler/tree/b373e91) | Two or more traces | Locations, default | Locations, with weather |
| --- | ---: | ---: | ---: |
| Continuous half hour | 7/9 | 0/9 | 1/9 |
| Two four-minute excerpts | 5/9 | 0/9 | 0/9 |
| Swapped half hours | 7/9 | 0/9 | 0/9 |
| Two excerpts with a 31-second gap error | 5/9 | 0/9 | 0/9 |

None of these 72 searches timed out. We used the same regional flight and weather files for the long and short inputs. The aircraft that produced the sound may differ from the ones used to select a recording.

On a v9 replay, the continuous recordings returned one location in still air (about 19 m error) and two with weather (27 and 67 m). Two short clips per site still gave no locations. The trace counts stayed the same. V9 returned no points on the 36 mismatches, with no timeouts in the 72 searches. These sites informed development of v9.

<details>
<summary>How we chose these nine sites</summary>

We excluded previously tested stations from the April 7–9, 2024 study. All nine additional stations were over 10 km from a medium or large airport. Each recording had device timing and a known duration. We used the earliest qualifying second pass within two hours of the start, with at least two minutes on either side of both passes.

We required two different propeller aircraft with closest approaches 250–1,560 seconds apart, courses about 20 degrees or more from parallel or opposite, speed of 40–140 m/s, geometric height over 250 m and slant distance up to 3.5 km. Each track needed at least five reports and gaps of at most 20 seconds. The selected half hour ended two minutes after the second pass or 30 minutes after the start, whichever came later. We centered each shorter clip on a predicted pass.

The 10 km square moved independently by up to 4 km per axis (NumPy seed 718316). We estimated height at its center, rounded to 10 m, and used ±80 seconds around the device time. For the swaps, each station received the next recording in selection order, wrapping around at the end.

</details>

## How accurate do the timestamps need to be?

The solver can correct **one shared offset**. A gap error moves only the second flight and can make the two tracks fit somewhere else.

We expanded the [Livermore phone comparison](field-validation.md) from 17 pairs to all 53 eligible combinations at the same position on the same UTC day with no overlap and at most one hour between starts. These reuse recordings from two sites.

| Phone test | Default | With weather |
| --- | ---: | ---: |
| Original 17 pairs | 3 locations | 5 locations |
| All 53 pairs, including the 17 | 8 locations (7.5–306 m) | 14 locations (39–365 m) |
| Second start moved by 5 seconds | 5 locations (143–503 m) | 6 locations (103–526 m) |
| Second start moved by 31 seconds, v3 | 1 location (544 m) | 0 locations |
| Second start moved by 31 seconds, v4 | 0 locations | 0 locations |
| One flight removed, 72 tests | 0 locations | 0 locations |

For the ten comparisons returning a point with both the original and five-second-shifted timing, the estimates moved **144–536 m**. Keep any original fractional timestamps. We repeated all 462 phone runs with [v5](flight-checks.md), including both weather settings and every control. Each returned position matched the previous one and the other runs still gave no answer.

In every unaltered pair with a location, each selected path had a regional report within 100 m of the corresponding study track at that time. Proximity alone cannot verify identity. We found distinct matching paths for both flights in 36 pairs and removed each in turn, including other segments of the matched aircraft. The 31-second error exposed a failure after v3 was frozen. We replayed every v3 estimate after fixing it.

[Recording credits and data sources](../RIGHTS.md) · [Earlier tests and study protocols](field-validation.md)

## Which phone recordings give a point?

Two clear traces still need two matching flight paths. With v7, the detector found both traces in 45 of the 53 phone pairs. Each reported location used paths consistent with the study tracks. These are different combinations of recordings from just two sites.

| Same 53 pairs | Locations | Within 150 m | Median error when answered | Largest error |
| --- | ---: | ---: | ---: | ---: |
| [v6](https://github.com/KhyBolt/aircraft-doppler/tree/7a4e9ff), default | 8 | 5 | 105 m | 306 m |
| v7, default | 13 | 8 | 110 m | 306 m |
| v9, default | 14 | 8 | 130 m | 393 m |
| v10, default | 12 | 8 | 105 m | 313 m |
| v6, with weather | 14 | 11 | 85 m | 365 m |
| v7, with weather | 19 | 14 | 101 m | 365 m |
| v9, with weather | 19 | 14 | 100 m | 197 m |
| v10, with weather | 19 | 16 | 74 m | 167 m |

V10 found both pitch traces in 46 pairs. All 31 estimates across the two settings matched the study flights. The four large improvements with weather all shared **one recording**. In still air the solver withheld two earlier locations, one 6 m from the published phone position and one 393 m away. With a five-second error between starts, it returned two locations in still air and three with weather. The worst errors were 358 m and 317 m respectively.

The [portfolio example](https://khybolt.github.io/doppler/) is the best default run from this comparison. We chose the May 16 pair after measuring all 53 pairs. The search used a 10 km square, ±80 seconds around the first file's timestamp, the original gap of 2,488.596 seconds, a fixed 90 m ellipsoid height and still air. A fresh download yielded 275 flight segments and the same 8.3 m horizontal separation. Both selected flights matched the study paths. Only the finished example map uses the published reference point.

V9 detected both traces in 46 pairs. All 33 estimates across the two settings matched the study flights. The extra answer in still air missed by 393 m, increasing the median and worst errors. With weather the worst error fell to 197 m. These recordings informed development, so the results describe this specific set.

The 53 pairs reuse 37 recordings. In 16 pairs, one or both study paths lacked a matching regional flight report. Six recordings account for all 16. For those six, even before the archive checked height and split incomplete tracks, no eligible report came within 500 m horizontally of the reference path at the reported time. We checked from 15 seconds before the audio to five seconds after, limited to times covered by the study path. Another pair used one aircraft twice. V9 gave no locations on these 17 pairs.

For each of the other 36 pairs we found two distinct aircraft with reports within 100 m of the corresponding study tracks. Of those pairs, 33 gave two pitch traces and 19 returned a point with weather. The study tracks were used for scoring only.

V7, v9 and v10 withheld every location when we removed one flight (72 tests per setting) or moved the second start by 31 seconds (53 per setting). Smaller timing errors still slipped through. With a five-second error, v7 returned six locations in still air and five with weather. V9 returned five and four respectively, with errors up to 503 m and 317 m.

### What survives compression?

We replayed the **May 16 portfolio example** through the installed 0.8.0 package with the same saved tracks and timestamps. We encoded both full WAVs with FFmpeg 9.0.2. The MP4 files carried a blank video stream so the test exercised video decoding. The solver saw two pitch traces with each format and measured the same clip durations.

| Two files from the same phone | Result | Distance to published position |
| --- | --- | ---: |
| Original mono WAV | Both study flights matched | 8.3 m |
| MP4 with stereo AAC at 128 kbit/s | Both study flights matched | 52.9 m |
| Mono MP3 at 96 kbit/s | Withheld the position | — |

Only half the reserved sections of the first MP3 agreed with the prediction. This comparison uses a single pair. The website plays shorter, louder excerpts for listening. Use the full files from `example --showcase` to run the search.

#### Earlier tests across 53 pairs

We converted all 37 WAVs using FFmpeg. Each column counts locations in 53 pairs. The last row adds unrelated outdoor audio at the same root mean square level as each original clip. None of the conversions introduced a measurable start lag at 0.5 ms resolution.

| Audio | v5 | v7 | v5 with weather | v7 with weather |
| --- | ---: | ---: | ---: | ---: |
| AAC, 64 kbit/s | 13 | 17 | 13 | 18 |
| MP3, 64 kbit/s | 9 | 14 | 11 | 22 |
| Opus, 32 kbit/s | 10 | 14 | 13 | 21 |
| WAV with added noise | 10 | 14 | 9 | 18 |

The largest error with correct timing was 564 m. The selected paths remained consistent with the study tracks. Small changes in the sound can change which passes the detector picks and whether the timing checks pass. Keep the originals.

We moved the start of the second clip by 31 seconds in each of the four audio tests with weather. V5 gave one location in 212 trials, a miss of 1,605 m on a WAV with added noise. V6 repeated that error. V7 withheld all 212 locations.

### Does the additional speed check change the phone results?

V8 can only reject a previously reported position. We replayed the 181 answers with the [new test](flight-checks.md#can-we-catch-a-bad-location-when-both-flights-are-right), including the five-second edits. It kept 180 with the same coordinates. One Opus pair without weather lost its location, reducing that count from 14 to 13. The original WAV counts stayed at 13 without weather and 19 with weather.

### How much does the rough location or time affect the answer?

We changed the search center and start time for each of the 53 phone pairs three times. We used the same recordings, weather and flight files each time. V8 returned 19, 20 and 19 locations. All 19 original estimates appeared in every run. The largest change across those 57 repeats was **3.03 m**. The extra location was 133 m from the study point. The repeated estimates could still be up to 365 m from it.

The 10 km square moved independently by up to 1.4 km east or west and north or south. Both clip starts moved together by up to 70 seconds within the ±80 second search window. We used uniform draws with NumPy’s default generator seeded by `[7349271, pair_index, repeat_index]`, counting from zero. Adding a separate 31-second error to the second clip in the first repeat gave no locations in all 53 tests. These trials test the search with the same reports. A new download after changing the area or time could return different flights.

## What if I don't know the height?

The `auto` option estimates a single height for the recorder. At 145 additional locations the median difference from the terrain reference was 11 m. The largest difference was 335 m.

| Height used for the search | Median absolute difference | 90th percentile | Largest difference |
| --- | ---: | ---: | ---: |
| Terrain at the rounded center, no conversion | 32 m | 94 m | 535 m |
| Center converted to the WGS84 ellipsoid | 15 m | 62 m | 506 m |
| Median of five samples with conversion | 11 m | 54 m | 335 m |

The tool samples the rounded center and the middle of each quadrant. In 74 areas the samples differed by at least 50 m. Fifteen of those areas had height errors over 50 m. Only one of the other 71 areas did. Use a measured recorder height if you have one.

We chose the method before checking these 145 locations. The area centers were displaced by up to 4 km independently east and north, using random seed 98104635. We compared to the study's published terrain heights converted with the full EGM2008 grid. The reference describes ground elevation. We have no survey of microphone height.

**Effect on recording positions.** We repeated the v8 searches with the estimated height. On the 53 phone pairs the 96 m approximation replaced 90 m. Estimates rose from 13 to 14 in still air and from 19 to 20 with weather. All selected paths remained consistent with the study tracks. No location passed with a missing flight or a 31-second gap error. A five-second error still passed five times per setting. The 20 outdoor recordings returned three positions in each setting, down from four with weather. Weather-assisted errors were 38, 120 and 197 m. A better height estimate does not guarantee a closer position.

## What if the right aircraft is missing?

The first [1,200 newly generated trials](../evidence/field-reserved-v3.csv) exposed an error in v3. Of 600 ordinary positive recordings, v3 found two traces in all 600, returned 314 locations with the correct flights, and got 302 within 150 m. It also returned one location on the 600 controls. The point was only 31 m away, **but one of the aircraft was wrong**. That still counts as a failure.

V4 checks pitch at the exact point, time and source frequencies it proposes to report. Previously, in still air, a second fit that could change the speed of sound and move the point supplied one of the checks. The new search requires both fits to pass. It also compares each flight against a simple straight path inferred from audio alone. If that path explains both the fitted and withheld samples substantially better, the solver withholds the point. Neither check can invent a new location.

We then removed one real trajectory from each simulated catalogue and added a different plane on a similar course. Each replacement started 400–1,800 m away at the middle report, with up to six seconds of timing difference, up to 180 m of altitude change and random velocity changes. We kept the original audio.

| Wrong answers on similar flights | [v3](https://github.com/KhyBolt/aircraft-doppler/tree/38f0619) | v4 |
| --- | ---: | ---: |
| Development, seeds 800–999 | [13/200](../evidence/substitute-dev-v3.csv) | [3/200](../evidence/substitute-dev-v4.csv) |
| New scenes after fixing the checks, seeds 1200–1399 | [12/200](../evidence/substitute-test-v3.csv) | [3/200](../evidence/substitute-test-v4.csv) |

The three remaining errors on the new scenes were 438 m, 552 m and 1,031 m. This test deliberately supplies almost-plausible replacements. It measures a failure mode. The frequency of such cases in ordinary recordings is unknown.

Run the new scenes from the repository root with a clean output path.

```sh
python -m benchmarks.field_trials --substitute --seeds 1200 1400 --jobs 4 --output runs/substitutions.csv
```

For the v3 comparison, use the same generator with the solver package from `38f0619`. The [earlier waveform tests](field-validation.md) describe the simulator and success criteria.

## Does v4 work on unseen flight geometries?

We fixed [the v4 solver](https://github.com/KhyBolt/aircraft-doppler/tree/f00242d) before opening the next 200 seeds. Each supplied six positive recordings and six negative controls, all run through the normal offline recording pipeline. The six conditions for one seed share geometry. Count each abstention as a missed opportunity on a positive recording.

| New recordings, 200 of each type | Two traces | Returned a position | Correct flights in order and within 150 m |
| --- | ---: | ---: | ---: |
| Single steady tone | 200 | 183 | 181 |
| Changing mix of overtones | 200 | 167 | 167 |
| Street noise | 200 | 169 | 168 |
| Wind and temperature unknown | 199 | 32 | 30 |
| Sustained engine pitch changes | 200 | 0 | 0 |
| Wind and overlapping traffic | 200 | 26 | 24 |
| **Total** | **1,199** | **577** | **570** |

In the [full results](../evidence/field-independent-v4.csv), 574 of the 577 returned positions used the correct pair of aircraft. The median position error was 17 m and the median absolute clock error was 0.12 s among the 577. Three wrong assignments missed by 523 m, 1,298 m and 1,301 m. The last two shared one geometry. The 1,200 negative controls exposed two further errors. One duplicate trajectory gave a point 782 m away. One recording with a 31-second clock jump gave a point 115 m away. A wrong pair or an answer on a negative control counts as a failure even when the position happens to be close.

On the [earlier seeds 600–699](../evidence/field-reserved-v4.csv), v4 returned 274 of 600 positive positions, 273 with the right flights within 150 m. All 600 controls gave no answer. The discrepancy between these groups is why we keep testing new geometries.

### What about engines changing speed?

The variable test adds nine distracting flights per pass and varies the emitted pitch up to 0.055 Hz/s in either direction. Some cases hold the second engine steady, add oscillations or include wind and traffic. The controls drop a track or change the second pass time by 8–41 seconds. The comparison uses 40 geometries with five positive conditions and four controls per geometry.

| Variable-source trials | Two traces | Returned a position | Correct pair within 150 m | Locations on controls |
| --- | ---: | ---: | ---: | ---: |
| [v3](../evidence/variable-v3.csv) | 200/200 | 11/200 | 7/200 | 6/160 |
| [v4](../evidence/variable-v4.csv) | 200/200 | 6/200 | 6/200 | 1/160 |

V4 returned a position only when one engine stayed steady. The six errors were under 86 m. A single negative control with a time jump gave a point 167 m from the recorder. Reliable detection alone is insufficient to identify a location.

Run these checks from the version containing the matching solver and generator. The upper seed bound is excluded.

```sh
python -m benchmarks.field_trials --seeds 600 700 --jobs 4 --output runs/recheck.csv
python -m benchmarks.field_trials --seeds 1000 1200 --jobs 4 --output runs/new-scenes.csv
python -m benchmarks.field_trials --variable --seeds 500 540 --jobs 4 --output runs/engine-changes.csv
```
