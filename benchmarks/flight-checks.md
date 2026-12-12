# Can another flight explain the same sound?

Two similar paths can give nearly identical changes in pitch. We found an especially hard case by removing a flight and inserting a different one on a similar course. **Both versions gave 7 wrong locations in 200 such trials.** Two of those locations missed by over a kilometre.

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
