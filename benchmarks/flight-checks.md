# Can another flight explain the same sound?

Two similar paths can give nearly identical changes in pitch. We found an especially hard case by removing a flight and inserting a different one on a similar course. **Both v4 and v5 gave 7 wrong locations in 200 such trials.** Two of those locations missed by over a kilometre.

## Checking competing positions

The [previous search](https://github.com/KhyBolt/aircraft-doppler/tree/c533db1) could discard a competitor because its best location fell between points on the first grid. V5 refines the best start for every flight assignment retained by that survey. It also checks whether the advantage survives a small change to the assumed speed of sound or engine pitch. If the runner-up predicts the reserved audio materially better, the solver withholds the point. The reserved audio cannot promote the runner-up.

These changes stopped the three wrong assignments and two answers on controls in the [earlier 2,400 trials](field-audit.md). They also reduced the number of estimates on the 1,200 positive trials from 577 to 524. Of those 524, all used the correct flights and 520 were within 150 m. We used these failures while developing v5.

## New test after fixing the search

We froze v5 before scoring these scenes. Each row links to every trial, including the ones without an answer. A hit requires **both correct flights and an error of at most 150 m**. A control is a case where we expect no location.

| Test | Two traces on positives | Locations on positives | Hits | Wrong flights on positives | Locations on controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Usual conditions, v4](../evidence/assignment-audit-v4.csv) | 1,199/1,200 | 568 | 566 | 0 | 1/1,200 |
| [Usual conditions, v5](../evidence/assignment-audit-v5.csv) | 1,199/1,200 | 527 | 525 | 0 | 1/1,200 |
| [Changing pitch and extra traffic, v4](../evidence/variable-audit-v4.csv) | 500/500 | 10 | 9 | 1 | 1/400 |
| [Changing pitch and extra traffic, v5](../evidence/variable-audit-v5.csv) | 500/500 | 9 | 9 | 0 | 0/400 |
| [Similar replacement, v4](../evidence/substitute-audit-v4.csv) | — | — | — | — | 7/200 |
| [Similar replacement, v5](../evidence/substitute-audit-v5.csv) | — | — | — | — | 7/200 |

The usual set reuses each of 200 geometries under six positive conditions and six controls. The changing-pitch set uses 100 different geometries and nine conditions each. The replacement test uses another 200 geometries. See [how the tests work](field-audit.md). These are simulated recordings with a 3 km search square and ±20 seconds of clock uncertainty. The field tests use wider searches.

The one failure on the usual controls used the correct aircraft but the wrong timing. A 31-second cut moved the estimated location 1,930 m. On normal positive trials, the two errors beyond 150 m were 223 and 321 m, both in wind. Of the 200 recordings with both engines drifting in opposite directions, none returned a location.

## How much does weather matter?

We replayed the 400 windy and traffic-noise trials with the same audio, area, timestamps and flight reports. We supplied a constant wind and temperature in the usual weather file format. The perturbed files add up to 1 m/s of error to sound speed and up to 1.5 m/s to each horizontal wind component. The controls here are the 600 missing, ambiguous and time-shifted trials from the same seeds.

| Assumed air | Locations | Hits | Median error when reported | Locations on controls |
| --- | ---: | ---: | ---: | ---: |
| [Still air](../evidence/assignment-audit-v5.csv) | 52/400 | 50 | 30 m | 1/600 |
| [Exact simulated weather](../evidence/weather-exact-v5.csv) | 273/400 | 273 | 17 m | 0/600 |
| [Perturbed weather](../evidence/weather-perturbed-v5.csv) | 214/400 | 214 | 23 m | 1/600 |

The same timing error recurred with perturbed weather. This experiment measures sensitivity to wind and temperature. It cannot tell you how accurate a forecast is at the recorder. On the [53 real phone pairs](field-audit.md), both versions returned eight locations in still air and 14 with historical weather. The recordings came from only two sites.

## Can a short edit move the result?

Yes. We simulated 250 pairs of steady tones, then changed only when the second aircraft was heard. Each seed keeps the same flights, weather, noise, receiver and recording timestamp across all five trials. The direction of the shift varies by seed. The shifted recordings are timing controls. Any estimate on those counts as a failure, even if it chose both correct flights.

| Second sound shifted by | v5 locations | v6 locations | v6 wrong flight pairs | v6 largest error |
| --- | ---: | ---: | ---: | ---: |
| 0 s | 199/250 | 196/250 | 0 | 94 m |
| 5 s | 14/250 | 14/250 | 0 | 1,517 m |
| 10 s | 4/250 | 4/250 | 2 | 1,314 m |
| 20 s | 4/250 | 4/250 | 3 | 1,251 m |
| 40 s | 1/250 | 1/250 | 1 | 795 m |

The v6 check asks whether allowing a different clock for each sound fits better at a distant location. It selects the strongest distant challenger using the training audio. If that fit also leads overall, a near tie on reserved audio is enough to withhold the location. This caught the 1,930 m error above. On the usual trials it returned 524 locations, 522 hits and zero locations on 1,200 controls. It still missed the same 23 edits in the new timing test and the same seven lookalike replacements. Preserve the original start times of both clips.

## What changes when we check timing across flights?

V7 compares pitch errors as a fraction of the fitted engine tone. A 0.6 Hz error is a larger share of an 80 Hz tone than a 160 Hz tone. The limit is 0.85% per pass and 0.85 Hz across the pair, using root mean square errors on both fitted and reserved audio. The solver now checks for different start times under competing flight assignments too. It selects challengers on the fitting samples and withholds the answer if one also predicts the reserved sound well enough to dispute the location.

On the timing test above, v7 returned 185 of the 250 unedited locations. All were within 89 m with the correct flights. It missed 11 five-second edits and two ten-second edits, including one error of 812 m. It withheld every estimate on the longer edits. On the usual set it returned 503 locations with 501 hits. On the changing-pitch set it returned eight locations, all hits. It gave no answers on 1,600 controls. Five of the 200 replacements still passed, including errors of 1,034 m and 1,206 m.

An earlier development run on new geometries (seeds 5000–5749) exposed two wrong locations when a flight was missing, 826 m and 924 m away. A third wrong assignment among extra traffic missed by 625 m. Even choosing both correct flights could give a bad point. A small engine trend caused a 1,097 m error.

## New comparison on 4,750 trials

We froze the changes before scoring these recordings. We generated each group with different seeds. Conditions within a group reuse geometry, so these counts describe tests rather than independent recording sites. Each result file includes the trials without a location.

| Test | [v6 results](../evidence/comparison-v6.csv) | [v7 results](../evidence/comparison-v7.csv) | [v8 results](../evidence/comparison-v8.csv) |
| --- | ---: | ---: | ---: |
| Usual conditions, hits / answers out of 1,200 | 526 / 529 | 499 / 502 | 490 / 492 |
| Changing pitch and traffic, hits / answers out of 500 | 7 / 8 | 7 / 8 | 5 / 5 |
| Controls across those two groups, answers out of 1,600 | 2 | 1 | 1 |
| Lookalike replacements, answers out of 200 | 5 | 5 | 5 |
| Unedited timing, hits / answers out of 250 | 220 / 220 | 210 / 210 | 210 / 210 |
| Five-second edits, answers out of 250 | 15 | 17 | 13 |
| Ten-second edits, answers out of 250 | 6 | 2 | 2 |
| Twenty-second edits, answers out of 250 | 2 | 0 | 0 |
| Forty-second edits, answers out of 250 | 0 | 0 | 0 |

A hit requires the correct pair within 150 m. Any answer on a control, replacement or edit is a failure. All three versions missed by 1,065 m when the true flight was absent and by 1,222 m on a ten-second edit.

### Can we catch a bad location when both flights are right?

V6 and [v7](https://github.com/KhyBolt/aircraft-doppler/tree/985e913) both missed by 1,985 m when an engine changed pitch slightly. V8 withheld that location. It fits a second explanation to the audio alone, allowing a plane to change speed by up to 0.3 m/s each second along a straight path. It rejects the location when this alternative more than halves mean squared error on both fitted and reserved sound, and the average gain exceeds the estimated noise variance with a 1/16 Hz floor on standard deviation.

The check can only withhold a location. It also cost nine good answers in the usual tests and two in the changing-pitch tests. Only five of 500 changing-pitch trials returned locations in v8. Changing engine tones remain a major limitation.

## How do unreliable flight reports affect the result?

The ordinary simulation rounds positions. The `--reports` test also supplies speed, course and climb rate. It changes the measurements given to the solver while keeping the recording and hidden location fixed. This lets us measure the impact of mistakes in the flight history separately from changes in the audio.

Each track has a reporting interval between three and nine seconds. The simulated archive adds independent horizontal and vertical noise (3 m per horizontal axis and 1 m vertically), rounds coordinates to five decimals and rounds heights to 25 feet. Report times have 0.05 s of noise capped at ±0.15 s. Velocity noise is 0.3 m/s on each horizontal axis and 0.45 m/s vertically. These are standard deviations. The archive rounds speeds to one knot, courses to 0.1 degrees and climb rates to 64 feet per minute. It omits motion data on a random 10% of reports.

One audible flight turns in `turn`, `turnwind` and `turnlate`. Its turn rate stays between 0.008 and 0.023 radians per second. In `late` and `turnlate`, a random 12% of reports arrive a further 0.4–0.95 s late. These delays affect the reported timestamps only. The separate `clock` test changes the sound of the second pass by 31 seconds. The `missing` and `substitute` cases remove or replace one of the two flights.

These settings are stress tests. Real receivers can have different errors, including errors shared across reports. Use `--reports` with `--timing`, `--weather`, `--variable` or `--substitute` to repeat those experiments with noisy flight data.

```sh
python -m benchmarks.field_trials --reports --seeds 7100 7200 --jobs 4 --output runs/reports.csv
```

## What changed with noisy flight reports in v9?

**V9 returned 338 locations in 1,600 simulations with two listed flights.** It chose both correct flights every time it gave a location in that group. The median error was 16 m. Three locations missed by more than 150 m, with the largest error at 184 m.

The previous version returned 65 locations. V9 kept 41 of those and added 297. Its one answer on 600 controls is a warning. When we removed a flight and put a similar one in its place, the solver accepted the wrong aircraft and returned a point 157 m away (seed 8045).

| Scenario, 200 trials each | [v8](https://github.com/KhyBolt/aircraft-doppler/tree/aa18800) locations | v9 locations | v9 within 150 m with both flights correct |
| --- | ---: | ---: | ---: |
| Steady tone | 16 | 62 | 62 |
| Changing overtones | 4 | 42 | 42 |
| Turn | 43 | 68 | 68 |
| Wind | 0 | 5 | 3 |
| Wind and turn | 0 | 4 | 4 |
| Wind and road noise | 0 | 5 | 4 |
| Delayed reports | 1 | 69 | 69 |
| Turn and delayed reports | 1 | 83 | 83 |
| Missing flight | 0 | 0 | — |
| Second pass shifted by 31 seconds | 0 | 0 | — |
| Lookalike replacement | 0 | 1 | — |

[All 4,400 results](../evidence/comparison-v9.csv) include abstentions. Each solver detected at least two pitch traces in 1,599 of the 1,600 positive recordings. No run timed out. These simulations reuse 200 seeds across conditions. The wind cases use still air in the solver. See [the outdoor tests](field-audit.md) for recordings made in the field.

V9 estimates how far a late position report falls behind the flight. It checks the distance travelled against nearby speeds, then fits motion over nine reports where both positions and velocities agree. It also prefers pitch sweeps with enough sound on both sides of closest approach and checks more competing locations. A different clock for each pass can rule out a location when it improves predictions and leaves distant alternatives plausible.

We used seeds 7100–7199 for development. We started a first v9 run on 8000–8199 before finishing a numerical correction for tiny timing differences in the older regression tests. We reran the complete set with the final code. Both versions made the same release decisions on these seeds. Use the command below in each revision with different output paths.

```sh
python -m benchmarks.field_trials --reports --seeds 8000 8200 --jobs 4 --output runs/noisy-reports.csv
```

## What happens when engine pitch changes?

A plane can change pitch because it is moving, because the engine speed changes, or both. V10 allows a gradual trend over a long pass. It fits that trend on the training frames, keeps the same flight identities, then checks the prediction on reserved blocks. A separate test asks whether a change in engine power or a different time between passes also explains the recording. Those tests can veto a location.

V10 also fits a steady turn to nearby position and velocity reports when the motion supports it. When a flight reports height in steps, the downloader checks the recent spacing before allowing 25 ft or 100 ft of rounding in a gap. It still checks movement at both ends and splits gaps over 20 seconds.

**In 400 simulated pairs with gradual engine changes, v10 returned 150 locations.** All 150 used both correct flights and landed within 150 m. When both engines changed power, the solver still found two traces in every pair but withheld all 400 locations.

| Scenario | Pairs | Locations | Median error when answered | Largest error |
| --- | ---: | ---: | ---: | ---: |
| Gradual pitch changes | 200 | 58 | 17 m | 102 m |
| Gradual pitch changes during a turn | 200 | 92 | 13 m | 100 m |
| Power changes, straight or turning | 400 | 0 | — | — |
| Five-second edit | 400 | 0 | — | — |
| Similar flight replacing one missing flight | 400 | 1 | 556 m | 556 m |

**One wrong match survived.** In seed 8751 with gradual changes, a similar flight took the place of the real second flight. The solver matched the wrong plane and placed the recorder 556 m away. A good pitch fit on reserved audio can still agree with incomplete flight history.

[All 1,600 trials](../evidence/engine-v10.csv) used the same 200 seeds across eight scenarios. Each generated WAV went through audio detection, tracking and position estimation with noisy velocity and position reports. We used the failures on seeds 8629 and 8696 during development. Treat this as a regression test. For recorded sound see [the field measurements](field-audit.md).

The generator varies the pitch independently on each pass by 0.0005–0.005 Hz/s in either direction. The power trials instead add smooth steps of 0.35–2.75 Hz. The edit trials change the gap by five seconds in either direction. Run these checks with a new output filename.

```sh
python -m benchmarks.field_trials --reports --engine --seeds 8600 8800 --jobs 4 --output runs/engine.csv
```

## Repeat the tests

Use the matching solver revision. The upper seed is excluded. The two weather runs use generated JSON files and work offline.

```sh
python -m benchmarks.field_trials --seeds 2000 2200 --jobs 4 --output runs/usual.csv
python -m benchmarks.field_trials --variable --seeds 2200 2300 --jobs 4 --output runs/variable.csv
python -m benchmarks.field_trials --substitute --seeds 2300 2500 --jobs 4 --output runs/similar.csv
python -m benchmarks.field_trials --weather exact --seeds 2000 2200 --jobs 4 --output runs/known-weather.csv
python -m benchmarks.field_trials --weather perturbed --seeds 2000 2200 --jobs 4 --output runs/weather-error.csv
python -m benchmarks.field_trials --timing --seeds 3000 3250 --jobs 4 --output runs/timing.csv
```

The timing command was added in v6. The v5 timing run used the same waveform generator with the same offsets.

For the 4,750 trials use `--seeds 6000 6200` for the usual conditions, `--variable --seeds 6200 6300`, `--substitute --seeds 6300 6500` and `--timing --seeds 6500 6750`. Write each group to a separate CSV. The linked results combine them with a `test` column.
