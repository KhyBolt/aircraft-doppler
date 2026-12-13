# Source and fixture provenance

The Python package is a custom independent reconstruction developed in the
project owner's prior ChatGPT work and extended here. Public comparator
repositories informed the method comparison; no upstream implementation code,
weights, real aircraft data, or third-party media is included. The repository
does not designate a blanket redistribution or open-source license for the
program.

Both bundled WAVs and every input row in the two fixture sets were generated
algorithmically. They contain no recorded voices, real flights, actual
locations, or geographical basemaps. The original small synthetic test fixture
was documented as CC0 1.0 in the prior package; that applies to that fixture,
not to the program or to third-party sources. The wide signed-PCM WAV is the
exact generated input for the demonstrated 27-minute run.

The field replay links to [Eclipse Soundscapes record 21808323](https://doi.org/10.5281/zenodo.21808323),
archived by Henry Winter, MaryKay Severino, and the volunteer scientist, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its WAV excerpts are
generated locally, with samples copied losslessly into a new WAV header. The
original recording remains at Zenodo. The field replay obtains its historical
tracks from [adsb.lol contributors](https://github.com/adsblol/globe_history_2024)
under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The
[replay protocol](benchmarks/eclipse-505-protocol.md) documents how to derive
the exact regional flight cut from the public release. The field figure uses
the public-domain [USGS The National Map topo service](https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer)
and depicts derived spectral intensity and sampled fit residuals.

The standalone result map uses local or archived flight geometry and derived
solver scores. Automatic history queries go to the
[adsb.exposed public index](https://github.com/ClickHouse/adsb.exposed#data-source)
and use [adsb.lol contributors’ data](https://www.adsb.lol/docs/open-data/historical)
under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The exported
map credits this source when archived tracks were loaded.
Its optional browser basemap comes from the same USGS topographic tile service.
No basemap tiles are bundled or fetched by the CLI.

The automatically exported `tracks.csv` is a local extract of
[adsb.lol](https://www.adsb.lol/docs/open-data/historical) via
[ClickHouse](https://github.com/ClickHouse/adsb.exposed#data-source).
It retains that source's [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)
terms. The optional historical weather file contains NOAA GFS forecasts
from [Open-Meteo](https://open-meteo.com/en/docs/historical-forecast-api).
Weather data are credited to Open-Meteo under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The solver computes
wind vectors and path averages locally. The public endpoint used here is
for [noncommercial use](https://open-meteo.com/en/terms).

The [field evaluation](benchmarks/field-validation.md) and
[additional recording tests](benchmarks/field-audit.md) use public
[Eclipse Soundscapes](https://zenodo.org/communities/eclipsesoundscapes)
recordings by Henry Winter, MaryKay Severino, the participating data
collectors and [ARISA Lab, L.L.C.](https://doi.org/10.5281/zenodo.14888772),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The additional
tests use local excerpts and, for some short clips, contiguous minutes
joined in the original order.
The Chicago trials use Magaranth Rajkumar's
[Vireo Initiative acoustic data](https://doi.org/10.5281/zenodo.21246876)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We decoded
the original 30-second WAV files and resampled them locally for analysis.
Those runs used Open-Meteo for approximate ground elevation.
The study selections and search areas come from
[AircraftWitness](https://github.com/nyu-kr/aircraftwitness). Its
[flight-derived labels](https://github.com/nyu-kr/aircraftwitness/blob/main/NOTICE.md)
credit the AircraftWitness and adsb.lol contributors under ODbL 1.0.
Station heights use [USGS EPQS](https://epqs.nationalmap.gov/)
and [NOAA GEOID18](https://geodesy.noaa.gov/GEOID/GEOID18/).
Airport distance groups use [OurAirports](https://ourairports.com/data/).
The published evaluation includes aggregate measurements and generated
test cases. No third-party audio, station databases, weather files,
or surveillance data are redistributed here.

The desktop example and `example --showcase` download the original May 16
recordings R40 and R30 from [Praveen Pathak’s study](https://doi.org/10.5281/zenodo.24075029).
The comparison point on the map comes from the same study's results table.
The study data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The download includes the credit in `audio/SOURCE.txt`.

The [Livermore input verifier](benchmarks/livermore-inputs.md) acquires the
two original WAVs from Praveen Pathak, *Aeroplane data full analysis and
raw files*, v2 [Zenodo 24075029](https://doi.org/10.5281/zenodo.24075029),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It also
checks historical rows attributed to [adsb.lol contributors](https://www.adsb.lol/docs/open-data/historical)
under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) via
the [adsb.exposed public index](https://github.com/ClickHouse/adsb.exposed#data-source).
The repo contains an acquisition and verification recipe and aggregate
checksums. The clips are downloaded into the ignored `runs/` directory.
The checker emits only track counts and checksums. The linked
DopplerTrack result is a separate comparator with supplied tracks and
timing, credited in the input guide.

## Optional ground elevation

The `auto` height uses [Copernicus DEM GLO-90](https://doi.org/10.5270/ESA-c5d3d65) via the [Open-Meteo Elevation API](https://open-meteo.com/en/docs/elevation-api) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tool samples five rounded points, takes the median, adds the local geoid height and rounds to metres. The free API is for [noncommercial use](https://open-meteo.com/en/terms).

The package includes a reduced copy of the [public domain NGA EGM2008 model](https://cdn.proj.org/us_nga_README.txt) to convert terrain elevations into ellipsoidal heights. The source is the [2.5 arc minute GeoTIFF](https://cdn.proj.org/us_nga_egm08_25.tif) distributed by PROJ, with SHA-256 `4191d471eefebf24091b56dbc604353cb3b8cf8cc70e448bb9ae56a272bef17a`.

To reproduce `aircraft_doppler/egm2008.npy`, save that TIFF at the root of the checkout and run this with NumPy and Pillow. Pillow is only needed for regeneration.

```python
from PIL import Image
import numpy as np

with Image.open("us_nga_egm08_25.tif") as source:
    metres = np.array(source)
assert metres.shape == (4321, 8640)
decimetres = np.rint(metres[::12, ::12] * 10).astype("<i2")
np.save("aircraft_doppler/egm2008.npy", decimetres, allow_pickle=False)
```

The reduced grid starts at 90° N, 180° W and uses half-degree spacing. The tool interpolates between nodes and wraps longitude. Across the original grid nodes, absolute differences from the full model had a median of 0.05 m, a 99th percentile of 0.82 m and a maximum of 6.67 m. These numbers measure grid reduction only. [The terrain approximation](benchmarks/field-audit.md#what-if-i-dont-know-the-height) introduces a separate error.
