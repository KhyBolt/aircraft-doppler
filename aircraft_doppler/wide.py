"""Offline ridge fitting on a bounded square search lattice."""
import __main__
from dataclasses import asdict, replace
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from .artifacts import file_sha256 as _sha256
from .audio import audio_channels, make_spectrogram, read_audio
from .benchmark import STFT_SETTINGS, XYZ, _write_json
from .corroboration import ALTERNATIVE_LOSS_RATIO, PITCH_FLOOR_HZ
from .detection import (InsufficientEvidence, can_verify, detect_field_events,
                        detect_two_events_among_distractors, select_disjoint)
from .harmonics import HARMONIC_BAND_HZ, SINGLE_BAND_HZ, WINDOWS_S
from .io import load_inputs
from .matching import (
    CLOCK_BASINS, CLOCK_HALF_S, CLOCK_STEP_S, CLOCKS, LOCAL_HALF_S, LOCAL_STEP_S,
    MAX_FIELD_EVENTS, MAX_SPAN_M, NEAR_BEST_MSE_HZ2, PAIR_MSE_GAP_HZ2, SOUND_MPS,
    STAGES, TRACE_RMSE_LIMIT_HZ, BudgetExceeded, Profile, _deadline_check, _score_batch,
)
from .search import _time_offsets
from .stability import (DRIFT_PENALTY_S, MAX_DRIFT_HZ_S, MIN_DRIFT_SPAN_S, SPLIT_CLOCK_STARTS,
                        STARTS_PER_ASSIGNMENT, TIMING_SHIFT_M,
                        check_stability, fit_pair, refine_pitch, survey_modes)

PROFILE = "synthetic-wide-v2"
CLOCK_BOUND_REASON = "Best clock offset reaches the global uncertainty bound"
EDGE_M = 5000
SURVEY_M = 500
# In a 100 Hz tone, the historical 0.85 Hz error budget corresponds
# to 0.85% of the emitted frequency. Keep the same two-pass RMS budget
# while requiring each flight to meet that fractional error bound.
MAX_FRACTIONAL_ERROR = .0085
FIELD_STFT = dict(window_s=1., hop_s=.25, fft_s=2., fmin=40, fmax=850)
PROGRAM_SETTINGS = {"bounds_xy_m": [[-EDGE_M,EDGE_M],[-EDGE_M,EDGE_M]], "height_m": 0,
                    "survey_spacing_m": SURVEY_M, "clock_global_bounds_s": [-CLOCK_HALF_S,CLOCK_HALF_S],
                    "clock_global_step_s": CLOCK_STEP_S, "clock_global_offsets": len(CLOCKS),
                    "clock_local_half_width_s": LOCAL_HALF_S, "clock_local_step_s": LOCAL_STEP_S,
                    "clock_local_max_basins_per_pair_point": CLOCK_BASINS,
                    "clock_local_clipped_to_global": True,
                    "point_refinements": [{"spacing_m": s,"half_width_m": r,"max_separate_spatial_modes": n,
                                           "per_pair_refine_margin_hz2": m}
                                          for s,r,n,m in STAGES],
                    "sound_speed_mps": SOUND_MPS, "stft": STFT_SETTINGS, "detector_half_window_s": 32,
                    "fit_rmse_limit_hz": TRACE_RMSE_LIMIT_HZ, "near_best_loss_hz2": NEAR_BEST_MSE_HZ2,
                    "pair_gap_hz2": PAIR_MSE_GAP_HZ2, "maximum_support_span_m": MAX_SPAN_M}


def _pass_limits(frequencies):
    # No individual event can spend more than the budget for both.
    return np.minimum(MAX_FRACTIONAL_ERROR*np.asarray(frequencies), np.sqrt(2.)*TRACE_RMSE_LIMIT_HZ)


def _within_pair_limit(rmses):
    return np.mean(np.square(rmses)) <= TRACE_RMSE_LIMIT_HZ**2


def _points(rows):
    return [tuple(int(v) for v in row) for row in rows]


def _modes(table, points, spacing, limit, radius, pair_margin, *, edge_m=EDGE_M):
    """Represent separate spatial minima and plausible distinct track pairs."""
    tested = set(points)
    best = table.drop_duplicates(XYZ)
    by_site = {tuple(r[:3]): float(r[3]) for r in best.itertuples(index=False,name=None)}
    leaders = []
    viable = table.drop_duplicates(["flight_pair", "audio_pair"] if "audio_pair" in table else "flight_pair")
    if not viable.empty:
        viable = viable[viable.loss_hz2 <= viable.iloc[0].loss_hz2+pair_margin]
    # A fixed top-pair quota can discard an equally good alternative after
    # rounding on the coarse grid. Always keep each viable pair's best cell
    # unless already safely within a retained refinement square.
    for x,y,z in viable[XYZ].itertuples(index=False,name=None):
        if all(max(abs(x-p[0]),abs(y-p[1])) > max(0,radius-spacing) for p in leaders):
            leaders.append((x,y,z))
    overall_limit = len(leaders)+limit
    for x,y,z in by_site:
        if len(leaders) >= overall_limit:
            break
        q = (x,y,z)
        if not all(np.hypot(x-p[0],y-p[1]) >= 2*radius for p in leaders):
            continue
        around = [(x+dx,y+dy,z) for dx in (-spacing,0,spacing) for dy in (-spacing,0,spacing)
                  if dx or dy if abs(x+dx) <= edge_m and abs(y+dy) <= edge_m]
        if all(n in tested and by_site.get(n,np.inf) >= by_site[q] for n in around):
            leaders.append(q)
    return leaders


def _refine(centers, spacing, radius, *, edge_m=EDGE_M):
    return sorted({(x+dx,y+dy,z) for x,y,z in centers
                   for dx in range(-radius,radius+1,spacing) for dy in range(-radius,radius+1,spacing)
                   if abs(x+dx) <= edge_m and abs(y+dy) <= edge_m})


def _grid(points, score_table):
    table = pd.DataFrame(points,columns=XYZ)
    per_point = score_table.drop_duplicates(XYZ)[XYZ+["loss_hz2"]]
    return table.merge(per_point,on=XYZ,how="left",validate="1:1")


def _score_stage(scorer, points, output, spacing, pool=None):
    """Export only genuinely attempted cells, including an interrupted stage."""
    path = output / f"grid_{spacing}m.csv"
    try:
        if pool is not None:
            todo = [p for p in points if p not in scorer.cache]
            batches = (todo[i:i+16] for i in range(0, len(todo), 16))
            for rows, changes in pool.map(_score_batch, batches):
                scorer.cache.update(rows)
                for key, count in changes.items():
                    scorer.audit[key] += count
                _deadline_check(scorer.deadline)
        table = scorer.table(points)
    except BudgetExceeded:
        completed = [point for point in points if point in scorer.cache]
        if completed:
            _grid(completed, scorer.cached_table(completed)).to_csv(path, index=False)
        raise
    _grid(points, table).to_csv(path, index=False)
    return table


def _best_fit(table, event_count):
    """Describe a finite lowest-residual row, with no acceptance implication."""
    valid = np.isfinite(table[[*XYZ, "loss_hz2"]].to_numpy(float)).all(axis=1)
    if not valid.any():
        return None
    winner = table.loc[valid].iloc[0]
    return {"loss_hz2": float(winner.loss_hz2), "xyz_m": winner[XYZ].to_numpy(float).tolist(),
            "pair": str(winner.flight_pair), "clock_offset_s": float(winner.clock_offset_s),
            "per_event_rmse_hz": [float(np.sqrt(winner[f"event_{i}_loss_hz2"]))
                                  for i in range(1, event_count + 1)]}


def _compare_audio_pairs(table, traces):
    """Compare fractional errors across different audio windows.

    For a fixed pair the divisor is constant, so geometry, clock, identity,
    and all absolute error limits stay in measured Hz. A shallow sweep
    should not win just because it varies less in the first place.
    """
    spread = [max(TRACE_RMSE_LIMIT_HZ, np.std(t[:, 1])) for t in traces]
    power = {f"{a},{b}": spread[a]*spread[b] for a, b in combinations(range(len(traces)), 2)}
    relative = table.loss_hz2 / table.audio_pair.map(power)
    # Pruning preserves every row under the absolute release threshold. If
    # nothing is that close retain the lowest raw error as a diagnostic.
    viable = table.loss_hz2 <= TRACE_RMSE_LIMIT_HZ**2
    if not viable.any():
        return table, table.loss_hz2
    best = relative[viable].idxmin()
    # Express cross-pair proximity on the winning pair's own Hz² scale.
    score = relative * power[table.at[best, "audio_pair"]]
    order = score.where(viable, np.inf).sort_values(kind="stable").index
    return table.loc[order], score.loc[order]


def _field_halo(scorer, table, points, edge_m):
    """Finish a narrowly supported region interrupted by a refinement seam."""
    step = STAGES[-1][0]
    fine = set(points)
    while True:
        ranked, score = (_compare_audio_pairs(table, scorer.traces) if "audio_pair" in table
                         else (table, table.loss_hz2))
        loss = ranked.iloc[0].loss_hz2
        if loss > TRACE_RMSE_LIMIT_HZ**2:
            break
        near = ranked.loc[score <= loss+NEAR_BEST_MSE_HZ2, XYZ].drop_duplicates().to_numpy()
        if np.max(abs(near)) >= edge_m or np.linalg.norm(np.ptp(near, axis=0)) > MAX_SPAN_M:
            break
        missing = set(_refine(_points(near), step, step, edge_m=edge_m))-fine
        if not missing:
            break
        fine.update(missing)
        scorer.table(sorted(missing))
        table = scorer.cached_table()
    return sorted(fine), table


def _channel_events(audio, sample_rate, index, deadline, max_events, audit):
    # Keep peak memory independent of the duration of a long spectrogram.
    # Overlap by more than a full pass, then deduplicate in recording time.
    chunk = 600*sample_rate
    stride = chunk-120*sample_rate
    for start in range(0, len(audio), stride):
        _deadline_check(deadline)
        spec = make_spectrogram(audio[start:start+chunk], sample_rate, **FIELD_STFT)
        spec.t += start/sample_rate
        events, block = detect_field_events(spec, SOUND_MPS, max_events=max_events)
        del spec
        for key in ("supported_proposals", "rejected"):
            audit[key].extend(dict(diag, channel=index) for diag in block[key])
        for event, diag in zip(events, block["selected"], strict=True):
            yield event, dict(diag, channel=index)
        if start+chunk >= len(audio):
            break
    _deadline_check(deadline)


def _clip_events(path, channel, deadline, max_events, offset_s=0.):
    sample_rate = 2000
    audit = {"supported_proposals": [], "rejected": [], "channels_checked": []}
    selected = []
    with audio_channels(path, sample_rate, channel) as (duration, channels):
        for index, audio in channels:
            audit["channels_checked"].append(index)
            selected.extend(_channel_events(audio, sample_rate, index, deadline, max_events, audit))
            # Both channels share a clock. Never count an echo or another
            # harmonic of the same pass in the other channel as a second plane.
            if len(selected) > 1:
                selected = select_disjoint(selected, max_events)
            del audio
            if sum(can_verify(event) for event, _ in selected) >= min(2, max_events):
                break
    audit["selected"] = [diag for _, diag in selected]
    shifted = [replace(event, window_s=tuple(t + offset_s for t in event.window_s),
                       cpa_audio_s=event.cpa_audio_s + offset_s,
                       trace_points=(np.asarray(event.trace_points) + [offset_s, 0]).tolist())
               for event, _ in selected]
    return shifted, {**audit, "clip_start_offset_s": offset_s}, duration


def infer(audio_path, tracks_path, points_path, output, *, deadline=None, hardened=False, channel=0,
          field_detection=False, second_audio_path=None, clip_gap_s=None, edge_m=EDGE_M,
          clock_half_s=CLOCK_HALF_S, tracks_provider=None, workers=1):
    """Inference receives no scene ID, source frequencies, event picks, or truth."""
    start = perf_counter()
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    if (tracks_path is None) == (tracks_provider is None):
        raise ValueError("Supply a local track path or a track provider")
    paths = {"wav": Path(audio_path)}
    if tracks_path is not None:
        paths["tracks"] = Path(tracks_path)
        paths["candidates"] = Path(points_path)
    if second_audio_path is not None:
        paths["second_wav"] = Path(second_audio_path)
    settings = {**PROGRAM_SETTINGS, "bounds_xy_m": [[-edge_m, edge_m], [-edge_m, edge_m]],
                "clock_global_bounds_s": [-clock_half_s, clock_half_s],
                "clock_global_offsets": len(_time_offsets(clock_half_s, CLOCK_STEP_S))}
    report = {"profile":"synthetic-wide-v3-blocked" if hardened else PROFILE,"status":"abstained","settings":settings,
              "inputs_sha256":{k:_sha256(v) for k,v in paths.items()}}
    field = field_detection or second_audio_path is not None
    if field:
        report.update(profile="field-wide-v10", settings={
            **{k: v for k, v in settings.items() if not k.startswith("clock_local_")},
            "clock_global_step_s": LOCAL_STEP_S,
            "clock_global_offsets": round(2 * clock_half_s / LOCAL_STEP_S) + 1,
            "point_refinements": [{"spacing_m": STAGES[-1][0], "half_width_m": STAGES[-1][0],
                                   "continuous_starts_per_assignment": STARTS_PER_ASSIGNMENT,
                                   "survey_margin_hz2": STAGES[0][3], "refine_margin_hz2": STAGES[-1][3]}],
            "split_clock_starts": SPLIT_CLOCK_STARTS,
            "minimum_timing_shift_m": TIMING_SHIFT_M,
            "source_drift": {"max_hz_per_s": MAX_DRIFT_HZ_S, "penalty_s": DRIFT_PENALTY_S,
                             "min_trace_s": MIN_DRIFT_SPAN_S, "max_position_shift_m": MAX_SPAN_M/2},
            "max_field_events": MAX_FIELD_EVENTS,
            "split_loss_ratio": ALTERNATIVE_LOSS_RATIO,
            "stft": FIELD_STFT,
            "single_tone_band_hz": SINGLE_BAND_HZ,
            "harmonic_base_band_hz": HARMONIC_BAND_HZ,
            "field_detector_windows_s": WINDOWS_S,
        })
    def finish():
        report["inference_wall_s"] = round(perf_counter()-start,3)
        _write_json(output/"inference.json",report)
        return report

    lattice = range(-edge_m, edge_m + 1, SURVEY_M)
    candidates = list(product(lattice, lattice, (0,)))
    if tracks_provider is None:
        tracks, point_table, frame = load_inputs(paths["tracks"], paths["candidates"])
        supplied = _points(point_table[XYZ].to_numpy())
        if frame != "cartesian" or set(supplied) != set(candidates) or not np.allclose(
                point_table[XYZ], supplied, rtol=0, atol=0):
            raise ValueError(f"Wide search requires the full {2 * edge_m / 1000:g} × {2 * edge_m / 1000:g} km lattice")
        candidates = supplied
    try:
        _deadline_check(deadline)
        # Zero padding refines the peak grid, not the resolving power of a
        # one-second observation. Use the native spacing for the noise floor.
        hz_bin = 1/FIELD_STFT["window_s"]
        if second_audio_path is not None:
            first, first_audit, first_duration = _clip_events(paths["wav"], channel, deadline, 1)
            if clip_gap_s < first_duration:
                raise ValueError("--clip-gap-s must not be shorter than the first clip (the clips must not overlap)")
            second, second_audit, second_duration = _clip_events(paths["second_wav"], channel, deadline, 1, clip_gap_s)
            events = first + second
            detections = [dict(proposal, clip=clip) for clip, audit in enumerate((first_audit, second_audit), 1)
                          for proposal in audit["selected"]]
            audio_audit = {"selected": detections, "clips": [first_audit, second_audit]}
            report.update(clip_durations_s=[first_duration, second_duration],
                          recording_duration_s=first_duration + second_duration)
        elif field_detection:
            events, audio_audit, duration = _clip_events(paths["wav"], channel, deadline, MAX_FIELD_EVENTS)
            detections = audio_audit["selected"]
            report["recording_duration_s"] = duration
        else:
            sr, audio = read_audio(paths["wav"], channel=channel)
            report["recording_duration_s"] = len(audio) / sr
            spec = make_spectrogram(audio, sr, **STFT_SETTINGS)
            del audio
            _deadline_check(deadline)
            events, detections, audio_audit = detect_two_events_among_distractors(spec, SOUND_MPS)
            hz_bin = float(np.median(np.diff(spec.f)))
            del spec
    except BudgetExceeded as error:
        report.update(status="timed_out", abstention_reasons=[str(error)])
        finish()
        raise
    except InsufficientEvidence as exc:
        report.update({"audio_audit":getattr(exc,"audit",{}),"abstention_reasons":[str(exc)]})
        return finish()
    report.update({"audio_only_detection":detections,"audio_audit":audio_audit})
    if not events:
        report["abstention_reasons"] = ["No supported descending tone was found (0 passed discovery)"]
        return finish()
    if len(events) == 2:
        report["audio_event_separation_s"] = round(events[1].cpa_audio_s-events[0].cpa_audio_s,3)
    _write_json(output/"detected_events.json",[asdict(e) for e in events])
    use_traces = None
    if hardened and len(events) >= 2:
        from .corroboration import (SETTINGS as HOLD_SETTINGS, MIN_TRAIN_OBSERVATIONS, MAX_SHAPE_RMSE_RATIO,
                                    MIN_HELDOUT_BLOCKS, split_trace, check_locked_hypothesis)
        report["corroboration_settings"] = {**HOLD_SETTINGS,"require_full_track_coverage_and_disjoint_windows":True}
        if field:
            report["corroboration_settings"].update(
                jitter_source="training_residual_differences", jitter_min_sample_spacing_s=FIELD_STFT["window_s"],
                native_frequency_spacing_hz=hz_bin,
                short_pass_split={"below_s": 48., "center_quantiles": [1/6, .5, 5/6],
                                  "block_s": 4., "guard_s": 1., "min_center_spacing_s": 8.},
                max_audio_only_rmse_ratio=MAX_SHAPE_RMSE_RATIO,
                audio_only_loss_ratio=ALTERNATIVE_LOSS_RATIO, minimum_pitch_error_floor_hz=PITCH_FLOOR_HZ,
                max_fractional_pitch_error=MAX_FRACTIONAL_ERROR, pair_rmse_limit_hz=TRACE_RMSE_LIMIT_HZ)
        if any(first.window_s[1] >= second.window_s[0] for first, second in zip(events, events[1:])):
            report["abstention_reasons"] = ["Detected events overlap and are not independent evidence"]
            return finish()
        use_traces,held_blocks = zip(*(split_trace(event.trace_points, field=field) for event in events))
        report["corroboration_observations"] = [{"fit_frames":len(fit),"verification_blocks":len(held)}
                                                for fit,held in zip(use_traces,held_blocks)]
        eligible = [i for i, fit in enumerate(use_traces) if len(fit) >= MIN_TRAIN_OBSERVATIONS
                    and len(held_blocks[i]) >= MIN_HELDOUT_BLOCKS]
        if len(eligible) < 2:
            report["abstention_reasons"] = ["Insufficient audio for guarded fit and verification"]
            return finish()
        if len(eligible) != len(events):
            events = [events[i] for i in eligible]
            use_traces = [use_traces[i] for i in eligible]
            held_blocks = [held_blocks[i] for i in eligible]
        if len(detections) > 2:
            audio_audit["eligible_ridge_indices"] = eligible
    else:
        eligible = list(range(len(events)))
    atmosphere = None
    if tracks_provider is not None:
        # Request tracks only after audio has yielded an eligible search.
        provided = tracks_provider(report)
        if provided is None:
            if report["status"] == "abstained":
                report.update(status="archive_no_tracks",
                              abstention_reasons=["The archive returned no usable tracks for this region and time"])
            return finish()
        tracks, atmosphere = provided
        if atmosphere is not None:
            report["settings"]["propagation"] = "GFS, straight paths with path-averaged wind and temperature"
    report["input_track_ids"] = sorted(t.flight_id for t in tracks)
    scorer = Profile(tracks, events, deadline, trace_override=use_traces, clock_half_s=clock_half_s,
                     field=field, atmosphere=atmosphere)
    if field:
        report["audit"] = scorer.audit
        if not scorer.flights:
            report["abstention_reasons"] = ["No usable subsonic flight segments in this catalogue"]
            return finish()
    # Workers started by spawn need a real script they can import. A piped
    # Python session on Windows advertises "<stdin>" and can hang on startup.
    script = getattr(__main__, "__file__", None)
    parallel = workers > 1 and script and not str(script).startswith("<")
    pool = scorer.pool(workers) if parallel else None
    try:
        stage_points = [candidates]
        table = _score_stage(scorer, candidates, output, SURVEY_M, pool)
        report["stage_audit"] = [{"spacing_m":SURVEY_M,"positions":len(candidates),
                                  "feasible_positions":len(table.drop_duplicates(XYZ)),
                                  "audit_cumulative":dict(scorer.audit)}]
        if table.empty:
            report["abstention_reasons"] = ["No pair of distinct tracks covers both ridges at a common clock offset"
                                            if len(events) >= 2 else "No track covers the detected ridge"]
            return finish()
        modes = []
        stages = STAGES[-1:] if field else STAGES
        for k,(step,radius,limit,pair_margin) in enumerate(stages):
            if field:
                centers, modes = survey_modes(scorer, table, edge_m)
                radius = step
            else:
                previous_step = SURVEY_M if k == 0 else stages[k-1][0]
                reference = set(q for stage in stage_points for q in stage if all(v%previous_step==0 for v in q))
                centers = _modes(table,reference,previous_step,limit,radius,pair_margin,edge_m=edge_m)
            points = _refine(centers,step,radius,edge_m=edge_m)
            stage = _score_stage(scorer, points, output, step, pool)
            stage_points.append(points)
            all_points = sorted(set(q for group in stage_points for q in group))
            table = scorer.table(all_points)
            if field and len(events) >= 2:
                refined, table = _field_halo(scorer, table, points, edge_m)
                if len(refined) > len(points):
                    stage_points[-1] = points = refined
                    stage = _score_stage(scorer, points, output, step)
            report["stage_audit"].append({"spacing_m":step,"positions":len(points),
                                          "feasible_positions":len(stage.drop_duplicates(XYZ)),
                                          "centers_xyz_m":[list(q) for q in centers],
                                          "audit_cumulative":dict(scorer.audit)})

    except BudgetExceeded as error:
        report.update(status="timed_out", abstention_reasons=[str(error)], audit=dict(scorer.audit))
        best = _best_fit(scorer.cached_table(), min(2, len(events)))
        if best is not None:
            report["best_fit_diagnostic"] = best
        finish()
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    comparison = table.loss_hz2
    if field and "audio_pair" in table:
        table, comparison = _compare_audio_pairs(table, scorer.traces)
    table.to_csv(output/"final_scores.csv",index=False)
    by_pair = table.drop_duplicates(["flight_pair", "audio_pair"] if "audio_pair" in table else "flight_pair")
    by_pair.to_csv(output/"best_per_pair.csv",index=False)
    if len(events) == 1:
        report.update(best_fit_diagnostic=_best_fit(table, len(events)), audit=dict(scorer.audit),
                      abstention_reasons=["One ridge produced a fit; two are required to verify a location"])
        return finish()
    win = table.iloc[0]
    selected = tuple(map(int, win.audio_pair.split(","))) if "audio_pair" in table else (0, 1)
    if len(detections) > 2:
        audio_audit["matched_ridge_indices"] = [eligible[i] for i in selected]
        report["audio_event_separation_s"] = round(
            events[selected[1]].cpa_audio_s - events[selected[0]].cpa_audio_s, 3)
    near = table[comparison <= win.loss_hz2+NEAR_BEST_MSE_HZ2].drop_duplicates(XYZ)
    span = np.ptp(near[["x_m","y_m"]].to_numpy(float),axis=0)
    edge = bool((abs(near[["x_m","y_m"]]) == edge_m).any().any())
    span_too_wide = np.linalg.norm(span) > MAX_SPAN_M
    step = STAGES[-1][0]
    fine = set(stage_points[-1])
    complete = all((p[0]+dx,p[1]+dy,p[2]) in fine for p in near[XYZ].itertuples(index=False,name=None)
                   for dx,dy in ((0,0),(step,0),(-step,0),(0,step),(0,-step)))
    # Other independent flyover pairs may legitimately support the same place.
    # The spatial span tests all their fits; identity uncertainty compares only
    # competing aircraft assignments to the *same* chosen audio windows.
    same_audio = table[table.audio_pair == win.audio_pair] if "audio_pair" in table else table
    identities = same_audio.drop_duplicates("flight_pair")
    pair_gap = float(identities.iloc[1].loss_hz2-win.loss_hz2) if len(identities) > 1 else None
    pair_ambiguous = pair_gap is not None and pair_gap < PAIR_MSE_GAP_HZ2
    clock_edge = abs(win.clock_offset_s) >= clock_half_s
    verification_profile = scorer
    original = None
    if field and complete and not (edge or span_too_wide or clock_edge or pair_ambiguous):
        try:
            win = fit_pair(scorer, selected, win, edge_m)
            if hardened:
                drift = refine_pitch(scorer, selected, win, held_blocks, edge_m)
                if drift is not None:
                    original = scorer, held_blocks, win
                    win, use_traces, held_blocks, audio_audit["source_drift"] = drift
                    verification_profile = Profile(
                        tracks, events, deadline, trace_override=use_traces,
                        clock_half_s=clock_half_s, field=True, atmosphere=atmosphere)
        except BudgetExceeded as error:
            report.update(status="timed_out", abstention_reasons=[str(error)],
                          audit=dict(scorer.audit), best_fit_diagnostic=_best_fit(table, 2))
            finish()
            raise
        clock_edge = abs(win.clock_offset_s) >= clock_half_s-1.e-6
        edge = bool(max(abs(win.x_m), abs(win.y_m)) >= edge_m-1.e-6)
    rmses = np.sqrt(win[["event_1_loss_hz2","event_2_loss_hz2"]].to_numpy(float))
    reasons = []
    limits = None
    if field:
        limits = _pass_limits([win.event_1_source_hz, win.event_2_source_hz])
        if np.any(rmses > limits):
            reasons.append("At least one flight exceeds its pitch error limit")
        if not _within_pair_limit(rmses):
            reasons.append("The two flights exceed the combined pitch error limit")
    elif max(rmses) > TRACE_RMSE_LIMIT_HZ:
        reasons.append("At least one event exceeds the absolute ridge RMSE limit")
    if edge:
        reasons.append("Near-best sampled points touch the stated outer boundary")
    if span_too_wide:
        reasons.append("Near-best sampled points span too wide an area for a single point estimate")
    if not complete and not edge:
        reasons.append("Near-best sampled points lack a complete final neighborhood")
    if clock_edge:
        reasons.append(CLOCK_BOUND_REASON)
    report.update({"audit":dict(scorer.audit),
                   "best_fit_diagnostic":_best_fit(win.to_frame().T, 2),
                   ("retained_pair_count" if field else "number_of_feasible_pairs"):len(by_pair),
                   "pair_gap_hz2":pair_gap,"pair_ambiguous":bool(pair_ambiguous),
                   "near_best_grid":{"span_xy_m":span.tolist(),"point_count":len(near),
                                     "boundary":edge, "fine_neighborhood_complete":bool(complete)},
                   "abstention_reasons":reasons})
    if hardened:
        report["corroboration"],outside = check_locked_hypothesis(
            win, tracks, [use_traces[i] for i in selected], [held_blocks[i] for i in selected], SOUND_MPS, hz_bin,
            atmosphere=atmosphere, window_s=FIELD_STFT["window_s"] if field else None,
            max_rmse_hz=limits)
        reasons.extend(outside)
        if field and not outside and not _within_pair_limit([a["heldout_rmse_hz"] for a in report["corroboration"]]):
            reasons.append("The two flights exceed the combined pitch error limit on withheld audio")
        # Make track-identity ambiguity a release gate, not merely a missing tag.
        if pair_ambiguous:
            reasons.append("Near-tied track pairs do not identify the two sources")
        if field and not reasons:
            try:
                report["stability"], conflicts = check_stability(
                    verification_profile, selected, win, same_audio, [held_blocks[i] for i in selected],
                    candidates, edge_m, modes, original=original)
                reasons.extend(conflicts)
                _deadline_check(deadline)
            except BudgetExceeded as error:
                report.update(status="timed_out", abstention_reasons=[str(error)])
                finish()
                raise
    if not reasons:
        if hardened:
            report["evidence_grade"] = "conditional_on_supplied_track_catalogue"
        report.update({"status":"supported_in_this_fixture","estimated_xyz_m":win[XYZ].to_numpy(float).tolist(),
                       "estimated_clock_offset_s":float(win.clock_offset_s)})
        if not pair_ambiguous:
            report["estimated_pair"] = str(win.flight_pair)
    return finish()


def evaluate(report,truth):
    """Must be run separately from inference; adds the synthetic ground truth."""
    point = report.get("estimated_xyz_m")
    expected = truth["expected_outcome"]
    truth_xyz = truth["stationary_virtual_receiver_xyz_m"]
    err = float(np.linalg.norm(np.array(point)-truth_xyz)) if point is not None and truth_xyz is not None else None
    clock_err = abs(report["estimated_clock_offset_s"]-truth["clock_offset_s"]) if point is not None else None
    return {**report,"truth_used_for_inference":False,"truth":truth,"position_error_m":err,
            "clock_absolute_error_s":clock_err,"correct_track_pair":report.get("estimated_pair")==truth["correct_flight_pair"]
            if point is not None else None,
            "expected_behavior_observed":(point is None) if expected=="abstain" else bool(
                err is not None and err <= 150 and report.get("estimated_pair")==truth["correct_flight_pair"])}


def run(output,*,case_slugs=None,max_seconds=540,hardened=False,progress=print):
    from .wide_fixture import SCENES,make_scene
    from .wide_plot import plot_benchmark, plot_timeline
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose a new/empty directory to prevent mixing runs")
    scene_list = [scene for scene in SCENES if (scene.slug in case_slugs if case_slugs else scene.split != "pilot")]
    slugs = [scene.slug for scene in scene_list]
    if case_slugs and not set(case_slugs).issubset(slugs):
        raise ValueError("Unrecognized synthetic fixture name")
    t0 = perf_counter()
    deadline = t0+max_seconds
    run_summary = {"profile":"synthetic-wide-v3-blocked" if hardened else PROFILE,"status":"running","planned_cases":slugs,"cases_completed":{},
                   "max_wall_seconds":max_seconds,"settings":PROGRAM_SETTINGS}

    def checkpoint():
        run_summary["elapsed_wall_s"] = round(perf_counter()-t0,3)
        tmp = output/"summary.tmp"
        _write_json(tmp,run_summary)
        tmp.replace(output/"suite_summary.json")

    checkpoint()
    for scene in scene_list:
        try:
            _deadline_check(deadline)
            start = perf_counter()
            folder = output/scene.slug
            inputs = folder/"inputs"
            progress(f"{scene.slug}: generating 27-minute synthetic WAV…")
            make_scene(inputs,scene)
            _deadline_check(deadline)
            result = infer(inputs/"synthetic.wav",inputs/"tracks.csv",inputs/"candidates.csv",folder/"results",
                           deadline=deadline,hardened=hardened)
            truth = json.loads((inputs/"truth.json").read_text(encoding="utf-8"))
            summary = evaluate(result,truth)
            summary["case_wall_s"] = round(perf_counter()-start,3)
            _write_json(folder/"results"/"summary.json",summary)
            run_summary["cases_completed"][scene.slug] = summary
            checkpoint()
            point = summary["position_error_m"]
            outcome = f"{point:.1f} m position error" if point is not None else "abstained"
            progress(f"{scene.slug}: {outcome} in {summary['case_wall_s']:.1f} s")
        except BudgetExceeded:
            run_summary["status"] = "timed_out_partial"
            run_summary["first_unfinished_case"] = scene.slug
            break
    else:
        run_summary["status"] = "completed"
    checkpoint()
    if run_summary["cases_completed"] and perf_counter() < deadline:
        plot_benchmark(output,run_summary)
        if perf_counter() < deadline:
            plot_timeline(output,run_summary)
    checkpoint()
    return run_summary
