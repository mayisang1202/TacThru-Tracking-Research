"""Compare the unchanged baseline with an independent adaptive detector offline.

Both trackers start from the recording's saved mid-run state and consume every
frame in order. No camera, live configuration, or original recording is changed.
"""

import argparse
import copy
import csv
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml

from scripts.check_recording import check_recording, read_rows
from utils.proc_utils import KeypointsKFProcessor
from utils.experiment_metrics import recorded_window, recovery_after_boundary
from utils.sensor_adaptive_detection import make_adaptive_detector
from utils.sensor_evaluation import distribution, evaluate_tables, validity_summary
from utils.sensor_io import FramePreprocessor, SensorConfig, make_detector


METHODS = ("baseline", "adaptive")


def file_hashes(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def window_summary(results, elapsed, start, end):
    indices = np.flatnonzero((elapsed >= start) & (elapsed < end))
    if not len(indices):
        raise ValueError(f"窗口 [{start}, {end}) 中没有帧")
    valid = np.array([results[i]["valid"] for i in indices])
    return {
        "start_s": start, "end_s_exclusive": end, "frames": len(indices),
        "first_record_index": int(indices[0]), "last_record_index": int(indices[-1]),
        "program_valid_rate": float(valid.mean()),
        "all_markers_valid_frame_rate": float(valid.all(axis=1).mean()),
        "any_marker_invalid": validity_summary(valid.all(axis=1), elapsed[indices]),
        "per_marker": [{"marker_id": j, **validity_summary(valid[:, j], elapsed[indices])}
                       for j in range(valid.shape[1])],
        "note": "窗口内 loss episode 的索引相对该窗口；边界丢失可能在窗口外开始或结束。",
    }


def assert_result_matches(result, positions, valid, candidates, label):
    np.testing.assert_array_equal(result["valid"], valid, err_msg=label)
    np.testing.assert_allclose(result["marker"], positions, rtol=0, atol=1e-4, err_msg=label)
    np.testing.assert_allclose(result["all_kpts"], candidates, rtol=0, atol=1e-4, err_msg=label)


def replay_difference(result, positions, valid, candidates, label):
    """Audit coordinate differences; validity/count differences still stop comparison."""
    np.testing.assert_array_equal(result["valid"], valid, err_msg=label)
    if result["all_kpts"].shape != candidates.shape:
        raise ValueError(f"{label}: 录制检测器的候选数量发生变化")
    differences = {}
    for key, saved in (("marker", positions), ("all_kpts", candidates)):
        current = result[key]
        if not np.isfinite(current).all():
            raise ValueError(f"{label}: 非有限坐标")
        delta = current - saved
        differences[key] = {
            "matches_atol_1e_4": bool(np.allclose(current, saved, rtol=0, atol=1e-4)),
            "max_coordinate_difference_px": float(np.abs(delta).max()) if delta.size else 0.,
            "max_point_distance_px": float(np.linalg.norm(delta, axis=1).max()) if delta.size else 0.,
        }
    return differences


def compare_recording(recording, output, *, block_size=31, c=5.0, repeats=3, windows=(),
                      phase_spec=None, audit_coordinate_drift=False, evaluation_role="development"):
    recording, output = Path(recording).resolve(), Path(output).resolve()
    if output == recording or output.is_relative_to(recording):
        raise ValueError("对比输出必须位于原录像目录之外")
    if output.exists():
        raise ValueError("输出目录已存在，请使用新目录，避免覆盖旧结果")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats 必须是正整数")
    if evaluation_role not in ("development", "holdout"):
        raise ValueError("evaluation_role 必须是 development 或 holdout")
    names = [w[0] for w in windows]
    if len(names) != len(set(names)):
        raise ValueError("窗口名称不能重复")
    for name, start, end in windows:
        if not name or not np.isfinite([start, end]).all() or not 0 <= start < end:
            raise ValueError("窗口须有名称，且满足 0 <= START < END，边界必须有限")

    before = file_hashes(recording)
    if phase_spec is not None:
        phase_spec = copy.deepcopy(phase_spec)
        if (phase_spec.get("recording") != recording.name
                or phase_spec.get("frames_csv_sha256") != before.get("frames.csv")
                or phase_spec.get("original_events_sha256") != before.get("events.csv")):
            raise ValueError("图像阶段边界与录像名称/帧表/原始事件校验值不一致")
    checked = check_recording(recording)
    recorded_detector = checked["detector"]
    recorded_method = recorded_detector["name"]
    if recorded_method == "adaptive" and (block_size, c) != (recorded_detector["block_size"], recorded_detector["c"]):
        raise ValueError("核对自适应录像时需使用录制参数 "
                         f"--block-size {recorded_detector['block_size']} --c {recorded_detector['c']}")
    frames = read_rows(recording / "frames.csv")
    tracks = read_rows(recording / "displacements.csv")
    events = read_rows(recording / "events.csv")
    candidate_rows = read_rows(recording / "candidates.csv")
    metadata = json.loads((recording / "metadata.json").read_text(encoding="utf-8"))
    reference = np.load(recording / "reference_px.npy", allow_pickle=False)
    n, count = len(reference), len(frames)
    mono = np.array([int(row["monotonic_ns"]) for row in frames], dtype=np.int64)
    elapsed = (mono - mono[0]) / 1e9
    if phase_spec is not None:
        start_index, end_index = phase_spec.get("start_index"), phase_spec.get("end_index")
        if (phase_spec.get("version") != 1 or not phase_spec.get("definition")
                or type(start_index) is not int or type(end_index) is not int
                or not 0 < start_index < end_index < count):
            raise ValueError("图像阶段边界必须有定义且满足 0 < start < end < 帧数")
    for name, start, end in windows:
        if not np.any((elapsed >= start) & (elapsed < end)):
            raise ValueError(f"窗口 {name} 中没有帧")
    saved_positions = np.array([[float(r["x_px"]), float(r["y_px"])] for r in tracks]).reshape(count, n, 2)
    saved_valid = np.array([r["valid"] == "1" for r in tracks]).reshape(count, n)
    saved_candidates, cursor = [], 0
    for row in frames:
        size = int(row["candidate_count"])
        saved_candidates.append(np.array([[float(cand["x_px"]), float(cand["y_px"])]
                                          for cand in candidate_rows[cursor:cursor + size]]).reshape(-1, 2))
        cursor += size
    with np.load(recording / "initial_tracker.npz", allow_pickle=False) as initial:
        initial_x, initial_cov = initial["kf_x"].copy(), initial["kf_cov"].copy()

    results = {name: [] for name in METHODS}
    timing = {name: np.empty((repeats, count)) for name in METHODS}
    preprocess_timing = np.empty((repeats, count))
    replay_audit = []
    payload = copy.deepcopy(metadata["config"])
    payload["tracking"]["reference_path"] = str(recording / "reference.npz")
    if payload["camera"]["undistort"]:
        payload["intrinsics_path"] = str(recording / "intrinsics.yaml")
    prior_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "config.yaml"
            config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            config = SensorConfig(config_path)
            preprocess = FramePreprocessor(config)
            if preprocess.geometry != metadata["geometry"]:
                raise ValueError("重放预处理几何与原记录不一致")

            def new_trackers():
                detectors = {"baseline": make_detector(config, preprocess),
                             "adaptive": make_adaptive_detector(config, preprocess, block_size=block_size, c=c)}
                trackers = {name: KeypointsKFProcessor(reference, detector, sort_tolerance=None,
                                                       **config.tracker_kwargs())
                            for name, detector in detectors.items()}
                for tracker in trackers.values():
                    np.copyto(tracker.kf_x, initial_x)
                    np.copyto(tracker.kf_cov, initial_cov)
                return trackers

            # Warm up disposable instances, then restore fresh saved-state trackers.
            warm = new_trackers()
            raw = cv2.imread(str(recording / frames[0]["raw_file"]))
            processed = preprocess(raw)
            for tracker in warm.values():
                tracker(processed)
            for repeat in range(repeats):
                trackers = new_trackers()
                for i, row in enumerate(frames):
                    raw = cv2.imread(str(recording / row["raw_file"]))
                    start = time.perf_counter_ns()
                    processed = preprocess(raw)
                    preprocess_timing[repeat, i] = (time.perf_counter_ns() - start) / 1e6
                    order = METHODS if (i + repeat) % 2 == 0 else METHODS[::-1]
                    for name in order:
                        start = time.perf_counter_ns()
                        result = trackers[name](processed)
                        timing[name][repeat, i] = (time.perf_counter_ns() - start) / 1e6
                        if name == recorded_method:
                            if not audit_coordinate_drift:
                                assert_result_matches(result, saved_positions[i], saved_valid[i], saved_candidates[i],
                                                      f"{name} 重放不一致：帧 {i}")
                            if repeat == 0:
                                replay_audit.append(replay_difference(
                                    result, saved_positions[i], saved_valid[i], saved_candidates[i], f"帧 {i}"))
                        if repeat == 0:
                            results[name].append({key: result[key].copy()
                                                  for key in ("marker", "valid", "all_kpts")})
                        else:
                            prior = results[name][i]
                            assert_result_matches(result, prior["marker"], prior["valid"], prior["all_kpts"],
                                                  f"重复运行输出不一致：{name} 帧 {i}")
                print(f"完成离线重放 {repeat + 1}/{repeats}", flush=True)
    finally:
        cv2.setNumThreads(prior_threads)

    if file_hashes(recording) != before:
        raise ValueError("运行期间原录像文件发生变化，拒绝生成对比结论")
    output.mkdir(parents=True, exist_ok=False)
    replay_matches = all(item[key]["matches_atol_1e_4"] for item in replay_audit
                         for key in ("marker", "all_kpts"))
    report = {
        "comparison_version": 2, "recording": str(recording), "integrity_passed": True,
        "evaluation_role": evaluation_role,
        "recorded_detector": recorded_detector, "source_unchanged": True,
        f"{recorded_method}_replay_matches_recording": replay_matches,
        "baseline_source": "offline_replay_of_original_algorithm",
        "visual_phase_spec": phase_spec,
        f"{recorded_method}_replay_audit": {
            "policy": "audit_coordinates_require_validity_and_counts" if audit_coordinate_drift else "strict",
            "valid_flags_match_recording": True, "candidate_counts_match_recording": True,
            "coordinate_tolerance_px": 1e-4,
            **{key: {
                "different_frame_indices": [i for i, item in enumerate(replay_audit)
                                            if not item[key]["matches_atol_1e_4"]],
                "max_coordinate_difference_px": max(item[key]["max_coordinate_difference_px"] for item in replay_audit),
                "max_point_distance_px": max(item[key]["max_point_distance_px"] for item in replay_audit),
            } for key in ("marker", "all_kpts")},
        },
        "repeat_outputs_consistent": True, "frames": count, "markers": n,
        "adaptive_parameters": {"method": "gaussian", "threshold_type": "binary",
                                "block_size": block_size, "c": c},
        "shared_detection_options": {k: val for k, val in metadata["config"]["detection"].items()
                                     if k not in ("threshold", "threshold_mode")},
        "baseline_detection_options": metadata["config"]["detection"],
        "tracking_options": metadata["config"]["tracking"],
        "initialization": "两种方法均从 initial_tracker.npz 的 kf_x/kf_cov 开始；未重新采集或排序参考点。",
        "captured_host_read_fps": checked["host_read_fps"],
        "benchmark": {"repeats": repeats, "opencv_threads": 1,
                      "order": "每帧/每轮交替先运行原方法或新方法；各自状态独立。",
                      "scope": "同一进程离线检测+匹配+滤波耗时，预处理单列；不含 PNG 解码、结果检查、报告写入、界面或相机。"},
        "versions": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
        "source_sha256": before,
        "implementation_sha256": {name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
                                  for name in ("scripts/compare_adaptive_recording.py", "utils/sensor_adaptive_detection.py",
                                               "utils/proc_utils.py", "utils/sensor_io.py", "utils/sensor_evaluation.py",
                                               "utils/experiment_metrics.py")},
        "limitations": ["程序有效率不是人工正确率；候选增加不直接代表误检增加或改善。",
                        "阶段边界如提供则使用已保存的视觉判读；否则沿用按键。两者均不代表精确物理接触真值。",
                        "首次连续5帧有效也可能再次失效；全程未失效时恢复时间为不适用。",
                        ("本轮使用冻结参数评估留出录像；新轨迹尚待人工核对，不据此调参。" if evaluation_role == "holdout"
                         else "本轮属于开发分析，不是独立测试集；新轨迹没有人工核对。"),
                        "没有人工静止确认或中心真值，不将轨迹波动称为静止抖动/定位误差。",
                        "离线耗时不可与录制时耗时直接比较，也不可解释为实际相机 FPS 提升。"],
        "methods": {},
    }
    table = []
    for name in METHODS:
        method_dir = output / name
        method_dir.mkdir()
        synthetic_frames, synthetic_tracks, flat_candidates = [], [], []
        for i, (frame, result) in enumerate(zip(frames, results[name])):
            synthetic_frames.append({**frame, "candidate_count": str(len(result["all_kpts"])),
                                     "valid_count": str(int(result["valid"].sum()))})
            for j in range(n):
                point = result["marker"][j]
                delta = point - reference[j]
                valid = bool(result["valid"][j])
                synthetic_tracks.append({"record_index": i, "marker_id": j, "elapsed_s": frame["elapsed_s"],
                                         "valid": "1" if valid else "0", "x_px": float(point[0]), "y_px": float(point[1]),
                                         "dx_px": float(delta[0]) if valid else "",
                                         "dy_px": float(delta[1]) if valid else "",
                                         "magnitude_px": float(np.linalg.norm(delta)) if valid else ""})
            flat_candidates.extend({"record_index": i, "candidate_id": j, "x_px": float(pt[0]), "y_px": float(pt[1])}
                                   for j, pt in enumerate(result["all_kpts"]))
        metrics = evaluate_tables(synthetic_frames, synthetic_tracks, events if phase_spec is None else [],
                                  n, metadata["configured_fps"])
        # Recorded performance belongs to the acquisition, not to either replay.
        metrics.pop("performance")
        metrics["offline_tracking_ms"] = distribution(timing[name].ravel())
        metrics["offline_preprocess_ms"] = distribution(preprocess_timing.ravel())
        metrics["offline_processing_ms"] = distribution((timing[name] + preprocess_timing).ravel())
        metrics["offline_tracking_run_means_ms"] = timing[name].mean(axis=1).tolist()
        metrics["windows"] = {label: window_summary(results[name], elapsed, start, end)
                              for label, start, end in windows}
        if phase_spec is not None:
            metrics.pop("recovery")
            metrics["warnings"] = [warning for warning in metrics["warnings"]
                                   if warning != "没有完整的干扰开始/结束事件对，恢复指标不可用。"]
            metrics["phases"] = {}
            for label, left, right in (("before", 0, start_index), ("intervention", start_index, end_index),
                                       ("after", end_index, count)):
                entry = recorded_window(synthetic_frames, synthetic_tracks, n, metadata["configured_fps"],
                                        reference, left, right)
                entry.pop("performance")
                metrics["phases"][label] = entry
            method_valid = np.array([r["valid"] for r in results[name]])
            metrics["visual_recovery"] = {
                "all_markers": recovery_after_boundary(method_valid.all(axis=1), mono, start_index, end_index),
                "per_marker": [{"marker_id": j, **recovery_after_boundary(
                    method_valid[:, j], mono, start_index, end_index)} for j in range(n)],
            }
        report["methods"][name] = metrics
        write_json(method_dir / "metrics.json", metrics)
        write_csv(method_dir / "tracks.csv", synthetic_tracks)
        if flat_candidates:
            write_csv(method_dir / "candidates.csv", flat_candidates)
        else:
            (method_dir / "candidates.csv").write_text("record_index,candidate_id,x_px,y_px\n", encoding="utf-8")
        write_csv(method_dir / "frames.csv", [
            {"record_index": i, "elapsed_s": frame["elapsed_s"], "valid_count": frame["valid_count"],
             "candidate_count": frame["candidate_count"], "offline_tracking_mean_ms": float(timing[name][:, i].mean())}
            for i, frame in enumerate(synthetic_frames)])
        for window_name, entry in [("whole_recording", metrics), *metrics["windows"].items(),
                                   *metrics.get("phases", {}).items()]:
            table.append({"method": name, "window": window_name, "frames": entry["frames"],
                          "program_valid_rate": entry["program_valid_rate"],
                          "all_markers_valid_frame_rate": entry["all_markers_valid_frame_rate"],
                          "longest_invalid_frames": entry["any_marker_invalid"]["longest_invalid_run_frames"],
                          "longest_observed_loss_s": entry["any_marker_invalid"]["longest_observed_loss_s"]})
    write_csv(output / "summary.csv", table)
    write_json(output / "comparison.json", report)
    lines = ["局部自适应阈值离线对比（程序有效性，不是真实准确率）",
             f"录像：{recording.name}；{count} 帧；原录像未修改；{recorded_method} 重放与保存结果严格一致：{replay_matches}。",
             f"新方法：Gaussian adaptive，block_size={block_size}，C={c}；其余 blob 过滤和跟踪参数相同。"]
    for name, metrics in report["methods"].items():
        loss, timing_ms = metrics["any_marker_invalid"], metrics["offline_tracking_ms"]
        lines.append(f"{name}：点帧有效率 {metrics['program_valid_rate']:.2%}；全点有效帧 {metrics['all_markers_valid_frame_rate']:.2%}；"
                     f"最长部分无效 {loss['longest_invalid_run_frames']} 帧/{loss['longest_observed_loss_s']:.3f}s；"
                     f"离线检测+跟踪均值/P95 {timing_ms['mean']:.3f}/{timing_ms['p95']:.3f} ms。")
        for label, entry in {**metrics["windows"], **metrics.get("phases", {})}.items():
            lines.append(f"  {label}：{entry['program_valid_rate']:.2%}，全点有效帧 {entry['all_markers_valid_frame_rate']:.2%}")
    lines.extend(report["limitations"])
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="原录像外的新目录；拒绝覆盖")
    parser.add_argument("--block-size", type=int, default=31)
    parser.add_argument("--c", type=float, default=5.0)
    parser.add_argument("--repeats", type=int, default=3, help="完整离线重放轮数，用于同环境耗时比较")
    parser.add_argument("--evaluation-role", choices=("development", "holdout"), default="development",
                        help="记录数据用途；holdout 应使用事先冻结的参数，不据本轮结果调参")
    parser.add_argument("--phase-spec", type=Path, help="已校正的图像阶段 JSON；按帧边界计算前/中/后和恢复")
    parser.add_argument("--audit-coordinate-drift", action="store_true",
                        help="记录采集所用检测器的坐标重放差异；有效标志/候选数量仍必须一致。默认严格一致检查。")
    parser.add_argument("--window", nargs=3, action="append", default=[], metavar=("NAME", "START", "END"),
                        help="额外比较 [START,END) 秒窗口；不重置轨迹，不裁剪输入")
    args = parser.parse_args()
    windows = [(name, float(start), float(end)) for name, start, end in args.window]
    compare_recording(args.recording, args.output, block_size=args.block_size, c=args.c,
                      repeats=args.repeats, windows=windows,
                      phase_spec=json.loads(args.phase_spec.read_text(encoding="utf-8")) if args.phase_spec else None,
                      audit_coordinate_drift=args.audit_coordinate_drift, evaluation_role=args.evaluation_role)
    print((args.output / "report.txt").read_text(encoding="utf-8"))
    print(f"完整输出：{args.output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, cv2.error) as error:
        print(f"对比失败：{error}", file=sys.stderr)
        sys.exit(1)
