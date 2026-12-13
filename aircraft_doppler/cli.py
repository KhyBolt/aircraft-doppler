import argparse
from dataclasses import asdict
from pathlib import Path
import json
import os
import sys
from . import __version__
from .artifacts import file_sha256 as sha256
from .scenes import SCENES


def _print_location(result, output):
    if result["status"] == "supported_under_model":
        lat, lon = result["estimated_lat_lon"]
        print(f"Recorder estimate   {lat:.5f}, {lon:.5f}")
        print(f"Fitted start time   {result['estimated_audio_start_utc']}")
        print("Two flyovers support this estimate with the available flight tracks.")
    else:
        print("No verified location.")
        for reason in result["abstention_reasons"]:
            print(f"  - {reason}")
        if result.get("guidance"):
            print(result["guidance"])
    if result["ridges_detected"] is not None:
        print(f"Pitch traces   {result['ridges_detected']}    Flight segments   {result['track_segments']}")
    if result.get("terrain", {}).get("status") == "loaded":
        terrain = result["terrain"]
        print(f"Estimated height    {terrain['height_ellipsoid_m']} m above the WGS84 ellipsoid")
        relief = max(terrain["elevation_m"]) - min(terrain["elevation_m"])
        print(f"Sampled terrain varies by {relief:g} m. The search assumes one height everywhere.")
        print(terrain["attribution"])
    if "saved_csv" in result["flight_data"]:
        print(f"Offline tracks      {output / result['flight_data']['saved_csv']}")
    if "saved_json" in result["atmosphere"]:
        print(f"Offline weather     {output / result['atmosphere']['saved_json']}")
    print(f"Map and checks      {output / 'result-map.html'}")


def main():
    parser = argparse.ArgumentParser(description="Estimate a stationary recorder's location from aircraft flyovers.")
    parser.add_argument("--version", action="version", version=f"aircraft-doppler {__version__}")
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("app", help="Open the desktop file picker for audio or video")
    demo = sub.add_parser("demo",help="Run an independent synthetic two-flyover benchmark")
    demo.add_argument("--output",default="validation/demo")
    bench = sub.add_parser("benchmark", help="Replay bundled offline synthetic WAV without event picks")
    bench.add_argument("--fixture", default="fixtures")
    bench.add_argument("--output", required=True)
    wide = sub.add_parser("benchmark-wide", help="Run the fixed 27-minute, 10 × 10 km synthetic suite")
    wide.add_argument("--output", required=True)
    wide.add_argument("--profile", choices=("guarded","baseline"), default="guarded",
                      help="Use v0.4 guarded mode (default) or replay the v0.3 search gates.")
    wide.add_argument("--case", action="append", choices=[scene.slug for scene in SCENES],
                      help="Only run the selected synthetic case; repeat to select more than one.")
    wide.add_argument("--max-seconds", type=int, default=540, choices=range(1,541), metavar="1..540",
                      help="Cooperative wall-time budget (default 540; case-by-case checkpoint).")
    gen = sub.add_parser("make-fixture", help="Regenerate the from-scratch synthetic fixture")
    gen.add_argument("--output", required=True)
    fit = sub.add_parser("fit-trace",help="Fit an ideal straight-flight Doppler curve to a traced fundamental")
    fit.add_argument("trace",help="CSV columns audio_time_s,frequency_hz")
    fit.add_argument("--initial",nargs=4,type=float,required=True,metavar=("SPEED","SLANT","F0","DELAYED_CPA"))
    fit.add_argument("--sound-speed",type=float,default=343)
    fit.add_argument("--output",required=True)
    sp = sub.add_parser("spectrogram",help="Make a cached STFT from audio/video")
    sp.add_argument("audio")
    sp.add_argument("output")
    sp.add_argument("--rate",type=int,default=2000)
    sp.add_argument("--channel",type=int,default=0,help="Zero-based channel in the first audio stream")
    sp.add_argument("--window",type=float,default=2)
    sp.add_argument("--hop",type=float,default=0.25)
    sp.add_argument("--fmin",type=float,default=40)
    sp.add_argument("--fmax",type=float,default=700)
    locate = sub.add_parser(
        "locate", help="Find flyovers and rank locations with archived or local flight tracks")
    locate.add_argument("--audio", required=True, type=Path,
                        help="One local audio/video recording with two or more flyovers (PCM WAV or FFmpeg-readable)")
    locate.add_argument("--second-audio", type=Path, help="Optional later clip from the same stationary recorder if the flyovers are in separate files")
    timing = locate.add_mutually_exclusive_group()
    timing.add_argument("--second-start-utc", help="Timestamp of the second file's first sample, with timezone")
    timing.add_argument("--clip-gap-s", type=float,
                        help="Seconds between the two clip starts, if you know the gap directly")
    history = locate.add_mutually_exclusive_group()
    history.add_argument("--tracks", type=Path,
                         help="Read a regional flight CSV offline instead of fetching adsb.lol history")
    history.add_argument("--save-tracks", action="store_true",
                         help="Save the downloaded regional flights as tracks.csv in the output for offline reuse")
    locate.add_argument("--start-utc", required=True,
                        help="Approximate UTC of the first decoded audio sample, with timezone")
    locate.add_argument("--time-radius-s", type=int, default=80, metavar="1..3600",
                        help="Search this many seconds either side of --start-utc (default: 80)")
    locate.add_argument("--area-center", required=True, nargs=3,
                        metavar=("LAT", "LON", "HEIGHT_M|auto"),
                        help="WGS84 center and recorder height above the ellipsoid in metres. Use auto "
                             "to send rounded area samples to Open-Meteo for terrain height (noncommercial).")
    locate.add_argument("--area-width-km", type=int, default=10, metavar="1..30",
                        help="Full side length of the search square in kilometres (default: 10)")
    locate.add_argument("--published-reference", type=float, nargs=2, metavar=("LAT", "LON"),
                        help="Optional deliberately published benchmark point, shown only on the result map")
    locate.add_argument("--channel", type=int,
                        help="Use only this channel (default: try 0, then 1 if more passes are needed)")
    example = sub.add_parser(
        "example", help="Download two public Livermore phone clips and locate them with archived flights")
    example.add_argument("--showcase", action="store_true",
                         help="Use the May 16 portfolio example and show the study reference on the finished map")
    for command in (locate, example):
        command.add_argument("--weather", metavar="auto|FILE",
                            help="Optional historical wind and temperature. 'auto' sends the rounded center and "
                                 "dates to Open-Meteo (noncommercial use). A saved weather.json works offline.")
        command.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), metavar="1..16",
                            help="CPU processes to score locations (default up to 4). Use 1 on low-memory machines.")
        command.add_argument("--max-seconds", type=int, default=120, choices=range(1, 541), metavar="1..540",
                            help="Cooperative search time budget in seconds")
        command.add_argument("--output", type=Path, required=True,
                            help="New or empty directory for analysis results")
        command.add_argument("--json", action="store_true",
                            help="Print the full report in a terminal. Piped output is always JSON.")
    run = sub.add_parser("search",help="Search supplied bounded candidates and normalized tracks")
    run.add_argument("--tracks",required=True)
    run.add_argument("--candidates",required=True)
    run.add_argument("--config",required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio")
    source.add_argument("--spectrogram")
    run.add_argument("--output",required=True)
    run.add_argument("--channel",type=int,default=0,help="Zero-based channel in the first audio stream")
    grid = sub.add_parser("terrain-grid",help="Local DEM + geoid candidate grid (optional geospatial dependencies)")
    grid.add_argument("--bounds",type=float,nargs=4,required=True,metavar=("WEST","SOUTH","EAST","NORTH"))
    grid.add_argument("--spacing",type=float,default=200)
    grid.add_argument("--dem",required=True)
    grid.add_argument("--geoid",required=True)
    grid.add_argument("--output",required=True)
    grid.add_argument("--mic-height",type=float,default=1.5)
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import run_demo
        print(json.dumps(run_demo(args.output),indent=2))
    elif args.command == "benchmark":
        from .benchmark import benchmark
        result = benchmark(args.fixture, args.output)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "supported_in_this_fixture" else 2
    elif args.command == "benchmark-wide":
        from .wide import run
        info = run(args.output,case_slugs=args.case,max_seconds=args.max_seconds,
                   hardened=args.profile=="guarded",progress=lambda msg: print(msg,flush=True))
        cases = info["cases_completed"]
        print(json.dumps({"status":info["status"],"verified_cases":len(cases),"completed_case_names":list(cases),
                          "matching_expectation":sum(x["expected_behavior_observed"] for x in cases.values()),
                          "elapsed_wall_s":info["elapsed_wall_s"]},indent=2))
        return 3 if info["status"] != "completed" else (0 if all(x["expected_behavior_observed"] for x in cases.values()) else 2)
    elif args.command == "make-fixture":
        from .benchmark import make_fixture
        make_fixture(args.output)
    elif args.command == "fit-trace":
        import pandas as pd
        from .measurement import fit_ideal_trace
        table = pd.read_csv(args.trace)
        result = fit_ideal_trace(table.audio_time_s,table.frequency_hz,args.initial,args.sound_speed)
        Path(args.output).write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    elif args.command == "spectrogram":
        from .audio import make_spectrogram, read_audio, save_spectrogram
        try:
            sr, x = read_audio(args.audio, args.rate, args.channel)
            spec = make_spectrogram(x, sr, args.window, args.hop, args.fmin, args.fmax)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        save_spectrogram(spec,args.output)
        print(f"Saved {len(spec.t)} time frames and {len(spec.f)} frequency bins")
    elif args.command == "terrain-grid":
        from .io import write_geographic_grid
        print(write_geographic_grid(args.bounds,args.spacing,args.dem,args.geoid,args.output,args.mic_height))
    elif args.command == "app":
        from .desktop import main as desktop_main
        return desktop_main()
    elif args.command in ("locate", "example"):
        from .intake import locate_recording
        interactive = not args.json and sys.stdout.isatty()

        def progress(message):
            print(message, file=sys.stderr, flush=True)

        options = vars(args).copy()
        del options["command"], options["json"]
        try:
            if args.command == "example":
                from .example import example_inputs
                options.update(example_inputs(args.output, showcase=options.pop("showcase")),
                               output=args.output / "result")
            result = locate_recording(**options, progress=progress if interactive and sys.stderr.isatty() else None)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if not interactive:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            _print_location(result, options["output"])
        return 0 if result["status"] == "supported_under_model" else 2
    elif args.command == "search":
        import numpy as np
        from .audio import load_spectrogram, make_spectrogram, read_audio
        from .io import load_config, load_inputs
        from .search import best_per_pair, search
        out = Path(args.output)
        out.mkdir(parents=True,exist_ok=True)
        events,settings,stft_settings = load_config(args.config)
        if args.spectrogram:
            spec = load_spectrogram(args.spectrogram)
        else:
            try:
                sr, x = read_audio(args.audio, channel=args.channel)
                spec = make_spectrogram(x, sr, **stft_settings)
            except (OSError, ValueError) as error:
                parser.error(str(error))
        tracks, candidates, frame = load_inputs(args.tracks, args.candidates)
        scores,audit = search(tracks,candidates,events,spec,settings,lambda s:print(s,file=sys.stderr))
        scores.to_csv(out/"scores.csv",index=False)
        best_per_pair(scores).to_csv(out/"best_per_pair.csv",index=False)
        inputs = {k:v for k,v in vars(args).items() if k in ("tracks","candidates","config","audio","spectrogram") and v}
        manifest = {"method":f"experimental v{__version__}; homogeneous still-air propagation", "accuracy":"not field validated",
                    "inputs":{k:{"path":str(v),"sha256":sha256(v)} for k,v in inputs.items()},
                    "events":[asdict(e) for e in events],"search":asdict(settings),"stft":stft_settings,
                    "coordinate_frame":frame,"channel":args.channel,"audit":audit,"cached_stft_settings_verified":False if args.spectrogram else True,
                    "python":sys.version,"numpy":np.__version__}
        (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
        print(json.dumps({"matches":len(scores),"output":str(out)},indent=2))
        return 0 if len(scores) else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
