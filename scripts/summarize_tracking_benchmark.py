"""Verify timed vs plain outputs and summarize automatic-only tracking metrics."""

import argparse
import hashlib
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_tracking import METHODS, RESULTS, ROOT, STAGES, read_json, recordings, update_digest
from scripts.compare_adaptive_recording import file_hashes, read_rows, write_csv, write_json
from utils.experiment_metrics import recorded_window
from utils.proc_utils import match_keypoints
from utils.sensor_evaluation import distribution, stationary_metrics


def flat(prefix, summary):
    return {prefix + "_" + key: value for key, value in summary.items()}


def intervals(spec, count):
    bounds = {"whole": (0, count)}
    if spec:
        a, b = spec["start_index"], spec["end_index"]
        bounds.update(before=(0, a), intervention=(a, b), after=(b, count))
        if "cycles" in spec:
            envelope = spec["deformation"]
            bounds["deformation"] = envelope["start_index"], envelope["end_index"]
            for i, cycle in enumerate(spec["cycles"], 1):
                left, stop, back, right = (cycle[key]["record_index"] for key in (
                    "outbound_start", "endpoint_start", "return_start", "end_exclusive"))
                if not a <= left < stop < back < right <= b:
                    raise ValueError("Invalid cycle boundaries")
                bounds[f"cycle{i}"] = left, right
                bounds[f"outbound{i}"] = left, stop
                bounds[f"endpoint{i}"] = stop, back
                bounds[f"return{i}"] = back, right
    return bounds


def read_outputs(directory, n, count, expected):
    tracks = read_rows(directory / "tracks.csv")
    valid = np.array([r["valid"] == "1" for r in tracks]).reshape(count, n)
    xy = np.array([[r["x_px"], r["y_px"]] for r in tracks], np.float32).reshape(count, n, 2)
    candidates = [[] for _ in range(count)]
    for row in read_rows(directory / "candidates.csv"):
        candidates[int(row["record_index"])].append([row["x_px"], row["y_px"]])
    candidates = [np.array(c, np.float32).reshape(-1, 2) for c in candidates]
    digest = hashlib.sha256()
    for x, v, pts in zip(xy, valid, candidates):
        update_digest(digest, x, v, pts)
    if len(expected) != 3 or any(digest.hexdigest() != value for value in expected):
        raise ValueError(f"Profile changed tracking output: {directory}")
    return tracks, valid, xy, candidates


def module_samples(rows, count):
    result = {}
    for method in METHODS:
        subset = [r for r in rows if r["method"] == method]
        if len(subset) != count * 3:
            raise ValueError("Incomplete timing samples")
        for index, row in enumerate(subset):
            run, i = divmod(index, count)
            if (int(row["run"]), int(row["record_index"]), int(row["order"])) != (
                    run + 1, i, 1 + (run + i + METHODS.index(method)) % 2):
                raise ValueError("Incorrect replay order")
        values = {k: np.array([int(row[k]) for row in subset]).reshape(3, count)
                  for k in (*STAGES, "preprocess", "tracking", "processing")}
        np.testing.assert_array_equal(sum(values[k] for k in STAGES), values["tracking"])
        np.testing.assert_array_equal(values["tracking"] + values["preprocess"], values["processing"])
        result[method] = {k: v / 1e6 for k, v in values.items()}
    np.testing.assert_array_equal(result["baseline"]["preprocess"], result["adaptive"]["preprocess"])
    return result


def matching_diagnostics(identity, bounds, centers, prev, valid, candidates, gate, tables):
    """Use independent dark cores only where measurable. Never label accuracy."""
    n = valid.shape[1]
    nearest = np.full_like(valid, np.nan, dtype=float)
    gate_distance, picked_distance = nearest.copy(), nearest.copy()
    for i, pts in enumerate(candidates):
        indices, ok = match_keypoints(prev[i], pts, gate)
        np.testing.assert_array_equal(ok, valid[i])
        if len(pts):
            d = np.linalg.norm(centers[i, :, None] - pts[None], axis=-1)
            near = d.argmin(axis=1)
            nearest[i] = d.min(axis=1)
            gate_distance[i] = np.linalg.norm(prev[i].astype(float) - pts[near], axis=-1)
            picked_distance[i, ok] = d[ok, indices[ok]]
    measurable = np.isfinite(centers[:, :, 0])
    gate_distance[~measurable] = np.nan
    close = nearest <= 3
    events = {
        "missing_core_invalid": ~measurable & ~valid,
        "no_near_candidate_invalid": measurable & ~close & ~valid,
        "nearest_outside_gate_invalid": close & (gate_distance >= gate) & ~valid,
        "nearest_inside_gate_invalid": close & (gate_distance < gate) & ~valid,
        "near_available_selected_far": close & valid & (picked_distance > 3),
        "no_near_candidate_valid": measurable & ~close & valid,
    }
    if not np.array_equal(sum(mask for k, mask in events.items() if k.endswith("_invalid")), ~valid):
        raise ValueError("Invalid point partition mismatch")
    starts = ~valid & np.vstack((np.ones(n, bool), valid[:-1]))
    for label, mask in events.items():
        for i, j in np.argwhere(mask):
            distances = dict(nearest_to_core_px=nearest[i, j], nearest_to_previous_px=gate_distance[i, j],
                             selected_to_core_px=picked_distance[i, j])
            tables["matching_events"].append(dict(**identity, record_index=i, marker_id=j, event=label,
                loss_start=int(starts[i, j]), **{k: v if np.isfinite(v) else None for k, v in distances.items()}))
    for scope, (a, b) in bounds.items():
        subset = gate_distance[a:b]
        tables["matching"].append(dict(**identity, scope=scope, measurable=int(measurable[a:b].sum()),
            point_frames=(b-a)*n, invalid=int((~valid[a:b]).sum()),
            **{k: int(mask[a:b].sum()) for k, mask in events.items()},
            **{k+"_starts": int((mask[a:b] & starts[a:b]).sum()) for k, mask in events.items()
               if k.endswith("_invalid")},
            **flat("near_to_previous_px", distribution(subset[close[a:b]]))))


def deformation_interval(centers, start, end):
    ref = np.nanmedian(centers[:70], axis=0)
    amplitude = np.nanpercentile(np.linalg.norm(centers[start:end] - ref, axis=2), 85, axis=1)
    hits = np.flatnonzero(np.convolve(amplitude >= 0.55, [1, 1, 1], mode="valid") == 3)
    return int(start + hits[0]), int(start + hits[-1] + 3)


def summarize_motion(clip, spec, centers, times, bounds, tables):
    if bounds["deformation"] != deformation_interval(centers, *bounds["intervention"]):
        raise ValueError("Deformation envelope mismatch")
    source = read_json(RESULTS / spec["cycle_source"])["recordings"]
    rec = next(rec for rec in source if rec["id"] == clip)
    for i, cycle in enumerate(rec["approximate_cycles"], 1):
        a, b = bounds[f"cycle{i}"]
        original = cycle["motion"]["85"]
        steps = np.linalg.norm(centers[a:b] - centers[a-1:b-1], axis=-1)
        ref = np.ma.median(np.ma.masked_invalid(centers[a-5:a]), axis=0).filled(np.nan)
        offsets = np.linalg.norm(centers[a:b] - ref, axis=-1)
        row = dict(id=clip, cycle=i, start=a, end_exclusive=b, start_s=times[a], end_s=times[b],
                   measured_pairs=int(np.isfinite(steps).sum()), possible_pairs=steps.size)
        for name, values in (("peak_offset", offsets), ("peak_step", steps)):
            k, j = np.unravel_index(np.nanargmax(values), values.shape)
            if abs(values[k, j] - original[name]["px"]) > 1e-4:
                raise ValueError(f"{clip} {name} inconsistent with acquisition check")
            row.update({name+"_px": values[k, j], name+"_index": k+a, name+"_id": j})
        tables["motion"].append(row)


def auto_rows(identity, auto, scope, pre, tables):
    candidates = auto["candidates"]
    any_loss = auto["any_marker_invalid"]
    tables["all_and_phases"].append(dict(**identity, scope=scope,
        **{k: auto[k] for k in ("start_record_index", "end_record_index_exclusive", "start_elapsed_s",
          "last_frame_elapsed_s", "frames", "point_frames", "valid_point_frames", "invalid_point_frames",
          "program_valid_rate", "all_markers_valid_frame_rate", "no_markers_valid_frame_rate")},
        program_valid_drop_from_pre_pp=None if pre is None else 100*(pre-auto["program_valid_rate"]),
        **{k: any_loss[k] for k in ("loss_episode_count", "longest_invalid_run_frames", "longest_observed_loss_s")},
        **flat("candidates", candidates["count"]), **{k: v for k, v in candidates.items() if k != "count"},
        **flat("displacement_px", auto["valid_displacement_from_reference_px"])))
    for m in auto["per_marker"]:
        tables["per_marker"].append(dict(**identity, scope=scope,
            **{k: m[k] for k in ("marker_id", "program_valid_rate", "loss_episode_count",
                                 "longest_invalid_run_frames", "longest_observed_loss_s")},
            **flat("displacement_px", m["valid_displacement_from_reference_px"]),
            **flat("consecutive_valid_step_px", m["consecutive_valid_step_px"])))
    for m in [any_loss, *auto["per_marker"]]:
        for event in m["loss_episodes"]:
            tables["loss_episodes"].append(dict(**identity, scope=scope, marker_id=m.get("marker_id", "all"),
                                                **event))


def timing_rows(identity, raw, modules, bounds, tables):
    for key in ("preprocess", "tracking", "processing"):
        tables["timing"].append(dict(**identity, stage=key, **raw[f"offline_{key}_ms"]))
    for scope, (a, b) in bounds.items():
        for stage, values in modules.items():
            samples = values[:, a:b]
            tables["modules"].append(dict(**identity, scope=scope, stage=stage, **distribution(samples),
                **{f"run{i+1}_mean": float(v.mean()) for i, v in enumerate(samples)},
                fraction_of_tracking=(float(samples.sum()/modules["tracking"][:, a:b].sum())
                                      if stage in STAGES else None)))


def summarize_clip(root, clip, recording, spec, tables):
    base = root / clip
    report = read_json(base / "comparison.json")
    profile = read_json(root / "modules" / f"{clip}.json")
    count, n = report["frames"], report["markers"]
    if (report["source_sha256"] != profile["source"] or spec != report["visual_phase_spec"]
            or profile["frames"] != count or profile["opencv_threads"] != 1
            or report["benchmark"]["repeats"] != 3 or profile["opencv"] != report["versions"]["opencv"]):
        raise ValueError(f"Source or replay configuration mismatch for {clip}")
    recorded = report["recorded_detector"]["name"]
    audit = report[f"{recorded}_replay_audit"]
    tables["checks"].append(dict(id=clip, recording=recording.name, frames=count, recorded_detector=recorded,
        strict_match=report[f"{recorded}_replay_matches_recording"],
        marker_changed_frames=len(audit["marker"]["different_frame_indices"]),
        max_marker_distance_px=audit["marker"]["max_point_distance_px"],
        candidates_changed_frames=len(audit["all_kpts"]["different_frame_indices"]),
        max_candidate_distance_px=audit["all_kpts"]["max_point_distance_px"],
        validity_equal=audit["valid_flags_match_recording"], counts_equal=audit["candidate_counts_match_recording"],
        profile_digests_equal=True))
    modules = module_samples(read_rows(root / "modules" / f"{clip}.csv"), count)
    frames = read_rows(recording / "frames.csv")
    fps = read_json(recording / "metadata.json")["configured_fps"]
    times = np.array([float(row["elapsed_s"]) for row in frames])
    ref = np.load(recording / "reference_px.npy", allow_pickle=False)
    bounds = intervals(spec, count)
    role = "stationary" if not spec else ("formal_unsplit" if "cycles" in spec else report["evaluation_role"])
    trial = dict(id=clip, recording=recording.name, role=role, visual_phase_spec=spec, methods={})
    if "deformation" in bounds:
        with np.load(root / "modules" / f"{clip}_cores.npz") as data:
            centers = data["xy"]
        with np.load(recording / "initial_tracker.npz") as saved:
            initial = saved["kf_x"]
        summarize_motion(clip, spec, centers, times, bounds, tables)
        for scope, (a, b) in bounds.items():
            tables["boundaries"].append(dict(id=clip, scope=scope, start=a, end_exclusive=b,
                start_s=times[a], end_exclusive_s=times[b] if b < count else None, last_frame_s=times[b-1]))
    flags = {}
    for method in METHODS:
        identity = dict(id=clip, method=method)
        raw = report["methods"][method]
        tracks, valid, xy, candidates = read_outputs(base / method, n, count,
                                                     [d[method] for d in profile["sha256"]])
        flags[method] = valid
        if clip.startswith(("DS01-", "P01-")):
            archive = ("adaptive_holdout_20261212_b31_c5" if role == "holdout"
                       else "adaptive_development_20261211_b31_c5")
            old = read_rows(RESULTS / archive / clip / method / "tracks.csv")
            np.testing.assert_array_equal(valid.ravel(), [r["valid"] == "1" for r in old])
            tables["archive_checks"].append(dict(**identity, archive=archive,
                                                  compared_point_frames=valid.size, differences=0))
        timing_rows(identity, raw, modules[method], bounds, tables)
        synthetic = [{**f, "candidate_count": str(len(pts)), "valid_count": str(v.sum())}
                     for f, pts, v in zip(frames, candidates, valid)]
        automatic = {}
        result = dict(automatic=automatic, timing={k: v for k, v in raw.items() if k.startswith("offline_")})
        trial["methods"][method] = result
        for scope, (a, b) in bounds.items():
            auto = recorded_window(synthetic, tracks, n, fps, ref, a, b)
            performance = auto.pop("performance")
            if method == "baseline" and scope == "whole":
                trial["capture"] = performance
                tables["acquisition"].append(dict(id=clip, detector=recorded, frames=count, duration_s=times[-1],
                    configured_fps=fps, host_read_fps=performance["host_read_fps"],
                    **flat("read_interval_ms", performance["read_interval_ms"]),
                    intervals_gt_100ms=int((np.diff(times) > 0.1).sum()),
                    write_over_period_rate=performance["write_over_configured_period_frame_rate"],
                    **{k: v for stage, values in performance["timing_ms"].items()
                       for k, v in flat(stage, values).items()}))
            if scope == "whole" and auto["program_valid_rate"] != raw["program_valid_rate"]:
                raise ValueError("Recomputed validity differs")
            if scope in raw.get("phases", {}) and auto != raw["phases"][scope]:
                raise ValueError("Phase metrics differ")
            automatic[scope] = auto
            pre = raw["phases"]["before"]["program_valid_rate"] if spec else None
            auto_rows(identity, auto, scope, pre, tables)
        if spec:
            recovery = raw["visual_recovery"]
            result["recovery"] = recovery
            for entry in [{"marker_id": "all", **recovery["all_markers"]}, *recovery["per_marker"]]:
                tables["recovery"].append(dict(**identity, **entry))
            variants = [float(valid[a:b].mean()) for a in spec["start_transition_range_indices"]
                        for b in spec["end_transition_range_indices"]]
            sensitivity = dict(min_program_valid=min(variants), max_program_valid=max(variants))
            result["boundary_sensitivity"] = sensitivity
            tables["boundary_sensitivity"].append(dict(**identity, **sensitivity))
        else:
            stat = stationary_metrics([(0, times[-1])], times, valid, xy.astype(float))[0]
            result["stationary"] = stat
            rms = [m["position_rms_about_mean_px"] for m in stat["per_marker"]]
            tables["stationary_clips"].append(dict(**identity, frames=stat["frames"],
                **flat("rms_px", distribution([x for x in rms if x is not None]))))
            for m in stat["per_marker"]:
                tables["stationary"].append(dict(**identity, marker_id=m["marker_id"],
                    valid_samples=m["valid_samples"], position_rms_about_mean_px=m["position_rms_about_mean_px"],
                    **flat("consecutive_valid_step_px", m["consecutive_valid_step_px"])))
        if "deformation" in bounds:
            prev = np.concatenate((initial[None], xy[:-1]))
            matching_diagnostics(identity, bounds, centers, prev, valid, candidates,
                                 report["tracking_options"]["max_distance"], tables)
    for scope, (a, b) in bounds.items():
        old, new = [flags[key][a:b] for key in METHODS]
        tables["paired_validity"].append(dict(id=clip, scope=scope, both_valid=int((old & new).sum()),
            baseline_only=int((old & ~new).sum()), adaptive_only=int((~old & new).sum()),
            neither_valid=int((~old & ~new).sum()), delta_valid_pp=100*float(new.mean()-old.mean()),
            delta_all_valid_pp=100*float(new.all(axis=1).mean()-old.all(axis=1).mean())))
    return trial


def group_stats(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        scene = row["id"].rsplit("-", 1)[0]
        groups_to_include = [scene, "all"]
        if scene.startswith("LD"):
            groups_to_include.append("LD01")
        if scene in ("P01", "DS01"):
            groups_to_include.append(scene + ("_development" if int(row["id"][-1]) <= 2 else "_holdout"))
        for group in groups_to_include:
            groups[(group, *(row[k] for k in keys))].append(row)
    out = []
    for (group, *values), members in groups.items():
        item = dict(group=group, **dict(zip(keys, values)), clips=len(members))
        for field in fields:
            x = [m[field] for m in members if m[field] is not None]
            item[field + "_mean"] = float(np.mean(x)) if x else None
            item[field + "_sd"] = float(np.std(x, ddof=1)) if len(x) > 1 else None
        out.append(item)
    return out


def summarize(root):
    tables = defaultdict(list)
    clips = list(recordings())
    if len({folder for _, folder, _ in clips}) != 23:
        raise ValueError("Formal recording list changed")
    target = root / "summary"
    if target.exists() or root.is_relative_to(ROOT / "data"):
        raise ValueError("Use a new summary path outside data/")
    trials = [summarize_clip(root, *entry, tables) for entry in clips]
    tables["groups"] = group_stats(tables["all_and_phases"], ["method", "scope"],
        ["program_valid_rate", "all_markers_valid_frame_rate", "no_markers_valid_frame_rate",
         "loss_episode_count", "longest_invalid_run_frames", "longest_observed_loss_s", "candidates_mean",
         "program_valid_drop_from_pre_pp"])
    tables["paired_groups"] = group_stats(tables["paired_validity"], ["scope"], ["delta_valid_pp", "delta_all_valid_pp"])
    tables["timing_groups"] = group_stats(tables["timing"], ["method", "stage"], ["mean", "p50", "p95", "max"])
    tables["stationary_groups"] = group_stats(tables["stationary_clips"], ["method"], ["rms_px_mean"])
    tables["acquisition_groups"] = group_stats(tables["acquisition"], [],
        ["host_read_fps", "read_interval_ms_mean", "read_interval_ms_p95", "read_interval_ms_max",
         "write_ms_mean", "processing_ms_mean", "write_over_period_rate"])
    tables["module_groups"] = group_stats(tables["modules"], ["method", "scope", "stage"],
                                           ["mean", "p50", "p95", "max", "fraction_of_tracking"])
    target.mkdir()
    for trial in trials:
        write_json(target / (trial["id"] + ".json"), trial)
    for name, rows in tables.items():
        write_csv(target / f"{name}.csv", rows)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), None)
    code = ["scripts/benchmark_tracking.py", "scripts/summarize_tracking_benchmark.py",
            "docs/experiments/results/LD01_pilot/audit_motion.py"]
    write_json(target / "provenance.json", dict(
        clips=len(clips), frames=sum(row["frames"] for row in tables["checks"]),
        system=platform.platform(), cpu=cpu, unit="ms except modules/<ID>.csv (ns)",
        measured_runs=3, uninstrumented_runs=3, opencv_threads=1,
        algorithm_hashes="see each comparison.json",
        script_sha256={k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in code}))
    write_json(root / "artifact_sha256.json", file_hashes(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output.resolve())
