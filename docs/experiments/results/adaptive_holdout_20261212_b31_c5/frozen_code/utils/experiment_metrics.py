"""Recorded-output metrics with explicit visual phase boundaries and censoring."""

import numpy as np

from utils.sensor_evaluation import distribution, evaluate_tables


def recovery_after_boundary(valid, times_ns, start, end, stable_frames=5):
    """First N-valid post frames, including `end`; never call no failure a recovery."""
    valid = np.asarray(valid, dtype=bool)
    times_ns = np.asarray(times_ns, dtype=np.int64)
    if (valid.ndim != 1 or len(times_ns) != len(valid) or not 0 <= start < end < len(valid)
            or type(stable_frames) is not int or stable_frames < 1):
        raise ValueError("Invalid recovery inputs")
    result = {"stable_frames": stable_frames, "available_frames": len(valid) - end,
              "observation_span_s": int(times_ns[-1] - times_ns[end]) / 1e9,
              "invalid_during_intervention": int((~valid[start:end]).sum()),
              "onset_record_index": None, "confirmed_record_index": None,
              "onset_latency_s": None, "confirmation_latency_s": None,
              "sustained_to_recording_end": None, "final_sustained_onset_latency_s": None}
    if valid[start:end].all():
        return {**result, "status": "no_failure_observed_during_intervention"}
    run = 0
    result["status"] = "not_observed"
    for i in range(end, len(valid)):
        run = run + 1 if valid[i] else 0
        if run == stable_frames:
            onset = i - stable_frames + 1
            result.update(status="observed", onset_record_index=onset, confirmed_record_index=i,
                          onset_latency_s=int(times_ns[onset] - times_ns[end]) / 1e9,
                          confirmation_latency_s=int(times_ns[i] - times_ns[end]) / 1e9,
                          sustained_to_recording_end=bool(valid[onset:].all()))
            break
    invalid_after = np.flatnonzero(~valid[end:])
    final_onset = end + int(invalid_after[-1]) + 1 if len(invalid_after) else end
    if len(valid) - final_onset >= stable_frames:
        result["final_sustained_onset_latency_s"] = int(times_ns[final_onset] - times_ns[end]) / 1e9
    return result


def recorded_window(frames, tracks, marker_count, fps, reference, left=0, right=None):
    """Clip losses at window edges; all episode indices still refer to the original recording."""
    right = len(frames) if right is None else right
    if not 0 <= left < right <= len(frames):
        raise ValueError("Invalid phase interval")
    subset = tracks[left * marker_count:right * marker_count]
    report = evaluate_tables(frames[left:right], subset, [], marker_count, fps)
    for key in ("recovery", "recovery_stable_frames", "warnings", "stationary"):
        report.pop(key)
    report.update(start_record_index=left, end_record_index_exclusive=right,
                  start_elapsed_s=float(frames[left]["elapsed_s"]),
                  last_frame_elapsed_s=float(frames[right - 1]["elapsed_s"]))
    valid = np.array([r["valid"] == "1" for r in subset]).reshape(-1, marker_count)
    positions = np.array([[float(r["x_px"]), float(r["y_px"])] for r in subset]).reshape(-1, marker_count, 2)
    distances = np.linalg.norm(positions - np.asarray(reference)[None, :, :], axis=2)
    report["valid_point_frames"] = int(valid.sum())
    report["point_frames"] = int(valid.size)
    report["invalid_point_frames"] = int((~valid).sum())
    report["valid_count"] = distribution(valid.sum(axis=1))
    report["valid_displacement_from_reference_px"] = distribution(distances[valid])
    for entry in [report["any_marker_invalid"], *report["per_marker"]]:
        for episode in entry["loss_episodes"]:
            for key in ("start_record_index", "last_invalid_record_index", "recovered_record_index"):
                if episode[key] is not None:
                    episode[key] += left
            episode["starts_at_window_boundary"] = episode.pop("starts_at_recording_boundary")
            episode["open_at_window_end"] = episode.pop("open_at_recording_end")
    for j, entry in enumerate(report["per_marker"]):
        entry["valid_displacement_from_reference_px"] = distribution(distances[:, j][valid[:, j]])
        adjacent = valid[:-1, j] & valid[1:, j]
        entry["consecutive_valid_step_px"] = distribution(
            np.linalg.norm(np.diff(positions[:, j], axis=0), axis=1)[adjacent])
    return report
