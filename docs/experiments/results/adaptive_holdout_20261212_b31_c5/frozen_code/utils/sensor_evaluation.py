"""Descriptive tracking metrics; validity is never treated as ground-truth accuracy."""

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {"count": int(values.size), "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "max": float(values.max())}


def loss_episodes(valid, elapsed):
    """End-of-record losses have a lower-bound duration, never an invented last interval."""
    episodes = []
    start = None
    for i in range(len(valid) + 1):
        if i < len(valid) and not valid[i]:
            if start is None:
                start = i
        elif start is not None:
            observed_end = min(i, len(valid) - 1)
            episodes.append({
                "start_record_index": start, "last_invalid_record_index": i - 1,
                "invalid_frames": i - start, "observed_duration_s": float(elapsed[observed_end] - elapsed[start]),
                "recovered_record_index": i if i < len(valid) else None,
                "starts_at_recording_boundary": start == 0, "open_at_recording_end": i == len(valid),
            })
            start = None
    return episodes


def validity_summary(valid, elapsed):
    episodes = loss_episodes(valid, elapsed)
    return {"program_valid_rate": float(np.mean(valid)), "loss_episode_count": len(episodes),
            "longest_invalid_run_frames": max((e["invalid_frames"] for e in episodes), default=0),
            "longest_observed_loss_s": max((e["observed_duration_s"] for e in episodes), default=0.0),
            "loss_episodes": episodes}


def stable_validity(valid, times_ns, end_ns, limit_ns, stable_frames):
    """Search strictly after the end keypress, stopping before the next start keypress."""
    indices = np.flatnonzero((times_ns > end_ns) & (times_ns < limit_ns))
    run = 0
    for i in indices:
        run = run + 1 if valid[i] else 0
        if run == stable_frames:
            start = int(i) - stable_frames + 1
            return {"status": "observed", "onset_record_index": start,
                    "confirmed_record_index": int(i),
                    "onset_latency_s": int(times_ns[start] - end_ns) / 1e9,
                    "confirmation_latency_s": int(times_ns[i] - end_ns) / 1e9,
                    "available_frames": int(len(indices))}
    return {"status": "not_observed", "onset_record_index": None, "confirmed_record_index": None,
            "onset_latency_s": None, "confirmation_latency_s": None, "available_frames": int(len(indices))}


def recovery_metrics(events, valid, times_ns, stable_frames):
    relevant = [e for e in events if e["label"] in ("interference_start", "interference_end")]
    active = None
    pairs = []
    previous = None
    for event in relevant:
        ns = int(event["event_monotonic_ns"])
        index = int(event["record_index"])
        if ns < int(times_ns[index]) or (previous is not None and ns < previous):
            raise ValueError("干扰事件时间顺序异常，无法计算恢复指标")
        previous = ns
        if event["label"] == "interference_start":
            if active is not None:
                raise ValueError("重复的干扰开始标记：请检查 events.csv，开始/结束必须成对")
            active = event
        else:
            if active is None:
                raise ValueError("干扰结束缺少对应的开始标记")
            pairs.append((active, event))
            active = None
    reports = []
    for start, end in pairs:
        end_ns = int(end["event_monotonic_ns"])
        next_starts = [int(e["event_monotonic_ns"]) for e in relevant
                       if e["label"] == "interference_start" and int(e["event_monotonic_ns"]) >= end_ns
                       and e is not start]
        limit = min(next_starts) if next_starts else int(times_ns[-1]) + 1
        reports.append({
            "start_event_record_index": int(start["record_index"]),
            "end_event_record_index": int(end["record_index"]),
            "all_markers": stable_validity(valid.all(axis=1), times_ns, end_ns, limit, stable_frames),
            "per_marker": [{"marker_id": j, **stable_validity(valid[:, j], times_ns, end_ns, limit, stable_frames)}
                           for j in range(valid.shape[1])],
        })
    warnings = []
    if active is not None:
        warnings.append("最后一次干扰没有结束标记，未计算该次恢复。")
    if not pairs:
        warnings.append("没有完整的干扰开始/结束事件对，恢复指标不可用。")
    return reports, warnings


def stationary_metrics(windows, elapsed, valid, positions):
    reports = []
    for start, end in windows:
        if not np.isfinite([start, end]).all() or not 0 <= start < end <= elapsed[-1]:
            raise ValueError("静止区间须满足 0 <= 开始 < 结束 <= 记录末帧时间（秒）")
        indices = np.flatnonzero((elapsed >= start) & (elapsed < end))
        if len(indices) < 2:
            raise ValueError("静止区间至少需要包含两帧；使用左闭右开区间 [开始, 结束)")
        per_marker = []
        for j in range(valid.shape[1]):
            mask = valid[indices, j]
            points = positions[indices, j][mask]
            rms = float(np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))) if len(points) >= 2 else None
            adjacent = mask[:-1] & mask[1:]
            steps = np.linalg.norm(np.diff(positions[indices, j], axis=0), axis=1)[adjacent]
            per_marker.append({"marker_id": j, "valid_samples": int(mask.sum()),
                               "program_valid_rate": float(mask.mean()), "position_rms_about_mean_px": rms,
                               "consecutive_valid_step_px": distribution(steps)})
        reports.append({"start_s": start, "end_s": end, "frames": int(len(indices)), "per_marker": per_marker})
    return reports


def evaluate_tables(frames, tracks, events, marker_count, configured_fps, *, stationary=(), stable_frames=5):
    """Input tables must have passed check_recording; all rates are sample-weighted."""
    if not isinstance(stable_frames, int) or stable_frames < 1:
        raise ValueError("连续有效帧数必须是正整数")
    times = np.array([int(f["monotonic_ns"]) for f in frames], dtype=np.int64)
    elapsed = (times - times[0]) / 1e9
    valid = np.array([r["valid"] == "1" for r in tracks]).reshape(len(frames), marker_count)
    positions = np.array([[float(r["x_px"]), float(r["y_px"])] for r in tracks]).reshape(len(frames), marker_count, 2)
    counts = np.array([int(f["candidate_count"]) for f in frames])
    intervals_ms = np.diff(times) / 1e6
    recovery, warnings = recovery_metrics(events, valid, times, stable_frames)
    if not stationary:
        warnings.append("未指定人工确认的静止区间，不计算静止抖动。")
    if np.any(intervals_ms == 0):
        warnings.append("存在相同的读帧时间戳；帧间隔为零不代表无限帧率。")
    budget_ms = 1000 / configured_fps
    timing = {k: distribution([float(f[k]) for f in frames]) for k in
              ("preprocess_ms", "tracking_ms", "processing_ms", "write_ms")}
    return {
        "frames": len(frames), "markers": marker_count, "observed_span_s": float(elapsed[-1]),
        "program_valid_rate": float(valid.mean()), "all_markers_valid_frame_rate": float(valid.all(axis=1).mean()),
        "no_markers_valid_frame_rate": float((~valid.any(axis=1)).mean()),
        "any_marker_invalid": validity_summary(valid.all(axis=1), elapsed),
        "per_marker": [{"marker_id": j, **validity_summary(valid[:, j], elapsed)} for j in range(marker_count)],
        "candidates": {"count": distribution(counts), "below_reference_count_frame_rate": float((counts < marker_count).mean()),
                       "above_reference_count_frame_rate": float((counts > marker_count).mean()),
                       "zero_candidates_frame_rate": float((counts == 0).mean())},
        "performance": {"configured_fps": configured_fps,
                        "host_read_fps": (len(frames) - 1) / float(elapsed[-1]) if elapsed[-1] > 0 else None,
                        "read_interval_ms": distribution(intervals_ms), "timing_ms": timing,
                        "write_over_configured_period_frame_rate": float(np.mean([float(f["write_ms"]) > budget_ms for f in frames]))},
        "recovery_stable_frames": stable_frames, "recovery": recovery,
        "stationary": stationary_metrics(stationary, elapsed, valid, positions), "warnings": warnings,
    }
