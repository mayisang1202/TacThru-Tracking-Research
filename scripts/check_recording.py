"""Check image/CSV alignment and optionally replay the current tracking implementation."""

import argparse
import copy
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml

from utils.proc_utils import KeypointsKFProcessor
from utils.sensor_adaptive_detection import make_tracking_detector
from utils.sensor_io import FramePreprocessor, SensorConfig


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_recording(directory, *, replay=False):
    directory = Path(directory).resolve()
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    require(metadata.get("recording_version") == 1, "Unsupported recording version")
    require(metadata.get("status") == "complete", "Recording is incomplete/interrupted; keep files for inspection")
    frames = read_rows(directory / "frames.csv")
    require(len(frames) == metadata["committed_frames"] and len(frames) > 0, "Frame count mismatch or empty recording")
    reference = np.load(directory / "reference_px.npy", allow_pickle=False)
    n = len(reference)
    require(reference.shape == (metadata["config"]["num_kpts"], 2), "Invalid reference shape")
    with np.load(directory / "reference.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["points"], reference)
    tracks = read_rows(directory / "displacements.csv")
    candidates = read_rows(directory / "candidates.csv")
    events = read_rows(directory / "events.csv")
    require(len(tracks) == len(frames) * n, "Tracking row count mismatch")
    require(len(candidates) == sum(int(f["candidate_count"]) for f in frames), "Candidate row count mismatch")
    require({p.name for p in (directory / "raw").iterdir()} == {f"{i:08d}.png" for i in range(len(frames))},
            "Raw image files do not match committed frames (missing or orphan files)")
    for name, expected in metadata["provenance"]["source_sha256"].items():
        require(hashlib.sha256((directory / "source" / name).read_bytes()).hexdigest() == expected,
                f"Source snapshot checksum mismatch: {name}")
    with tempfile.TemporaryDirectory() as temporary:
        payload = copy.deepcopy(metadata["config"])
        payload["tracking"]["reference_path"] = str(directory / "reference.npz")
        if payload["camera"]["undistort"]:
            payload["intrinsics_path"] = str(directory / "intrinsics.yaml")
        cfg_path = Path(temporary) / "sensor.yaml"
        cfg_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        config = SensorConfig(cfg_path)
        preprocess = FramePreprocessor(config)
        require(preprocess.geometry == metadata["geometry"], "Calibration/preprocessing differs from recorded geometry")
        # Recordings made before detector selection always used baseline.
        detector_spec = metadata.get("detector", {"name": "baseline"})
        detector = make_tracking_detector(config, preprocess, detector_spec)
        tracker = KeypointsKFProcessor(reference, detector, sort_tolerance=None, **config.tracker_kwargs())
        with np.load(directory / "initial_tracker.npz", allow_pickle=False) as initial:
            require(initial["kf_x"].shape == (n, 2) and initial["kf_cov"].shape == (n, 2, 2), "Invalid initial state")
            require(np.isfinite(initial["kf_x"]).all() and np.isfinite(initial["kf_cov"]).all(), "Non-finite initial state")
            np.copyto(tracker.kf_x, initial["kf_x"])
            np.copyto(tracker.kf_cov, initial["kf_cov"])
        cursor = 0
        total_valid = 0
        previous_frame = previous_ns = None
        first_ns = int(frames[0]["monotonic_ns"])
        for i, info in enumerate(frames):
            frame_id, timestamp = int(info["frame"]), int(info["timestamp_ns"])
            mono = int(info["monotonic_ns"])
            require(int(info["record_index"]) == i, f"Nonsequential record_index at {i}")
            require(previous_frame is None or frame_id == previous_frame + 1, f"Noncontinuous frame IDs at {i}")
            require(previous_ns is None or mono >= previous_ns, f"Decreasing monotonic timestamps at {i}")
            require(abs(float(info["elapsed_s"]) - (mono - first_ns) / 1e9) < 1e-8, f"Elapsed time mismatch at {i}")
            previous_frame, previous_ns = frame_id, mono
            require(info["raw_file"] == f"raw/{i:08d}.png", f"Unexpected raw path at {i}")
            image_bytes = (directory / info["raw_file"]).read_bytes()
            require(hashlib.sha256(image_bytes).hexdigest() == info["sha256"], f"PNG checksum mismatch at {i}")
            raw = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            require(raw is not None and raw.shape == (config.raw_size[1], config.raw_size[0], 3), f"Invalid PNG at {i}")
            rows = tracks[i * n:(i + 1) * n]
            for marker_id, row in enumerate(rows):
                require(int(row["record_index"]) == i and int(row["frame"]) == frame_id
                        and int(row["marker_id"]) == marker_id and int(row["timestamp_ns"]) == timestamp,
                        f"Tracking alignment mismatch at {i}")
                require(row["valid"] in ("0", "1"), f"Invalid valid flag at {i}")
                require(abs(float(row["elapsed_s"]) - float(info["elapsed_s"])) < 1e-8, f"Track time mismatch at {i}")
                require(np.isfinite([float(row["x_px"]), float(row["y_px"])]).all(), f"Non-finite position at {i}")
                if row["valid"] == "0":
                    require(all(row[key] == "" for key in ("dx_px", "dy_px", "magnitude_px")), f"Invalid measurement at {i}")
                else:
                    delta = np.array([float(row["dx_px"]), float(row["dy_px"])])
                    np.testing.assert_allclose(delta, [float(row["x_px"]) - reference[marker_id, 0],
                                                      float(row["y_px"]) - reference[marker_id, 1]], rtol=0, atol=1e-4)
                    np.testing.assert_allclose(float(row["magnitude_px"]), np.linalg.norm(delta), rtol=1e-5, atol=1e-5)
            valid = np.array([int(r["valid"]) for r in rows], dtype=bool)
            require(int(valid.sum()) == int(info["valid_count"]), f"Valid count mismatch at {i}")
            total_valid += int(valid.sum())
            count = int(info["candidate_count"])
            detections = candidates[cursor:cursor + count]
            cursor += count
            for candidate_id, row in enumerate(detections):
                require(int(row["record_index"]) == i and int(row["frame"]) == frame_id
                        and int(row["candidate_id"]) == candidate_id, f"Candidate alignment mismatch at {i}")
            times = [float(info[k]) for k in ("preprocess_ms", "tracking_ms", "processing_ms", "write_ms")]
            require(np.isfinite(times).all() and min(times) >= 0 and abs(times[0] + times[1] - times[2]) < 1e-6,
                    f"Invalid timings at {i}")
            if replay:
                result = tracker(preprocess(raw))
                np.testing.assert_array_equal(result["valid"], valid, err_msg=f"Replay validity differs at {i}")
                positions = np.array([[float(r["x_px"]), float(r["y_px"])] for r in rows])
                measured = np.array([[float(r["x_px"]), float(r["y_px"])] for r in detections]).reshape(-1, 2)
                np.testing.assert_allclose(result["marker"], positions, rtol=0, atol=1e-4, err_msg=f"Replay positions differ at {i}")
                np.testing.assert_allclose(result["all_kpts"], measured, rtol=0, atol=1e-4,
                                           err_msg=f"Replay candidates differ at {i}")
        for event in events:
            i = int(event["record_index"])
            require(0 <= i < len(frames), "Event refers to missing frame")
            require(event["frame"] == frames[i]["frame"] and event["frame_timestamp_ns"] == frames[i]["timestamp_ns"],
                    "Event/frame mismatch")
    span = (int(frames[-1]["monotonic_ns"]) - first_ns) / 1e9
    return {
        "frames": len(frames), "markers": n, "events": len(events), "detector": detector_spec,
        "program_valid_rate": total_valid / (len(frames) * n),
        "host_read_fps": (len(frames) - 1) / span if span > 0 else None,
        "mean_processing_ms": float(np.mean([float(f["processing_ms"]) for f in frames])),
        "mean_write_ms": float(np.mean([float(f["write_ms"]) for f in frames])),
        "replay_matches": True if replay else None,
        "note": "valid rate is NOT accuracy; host_read_fps is not hardware exposure FPS",
    }


def main():
    parser = argparse.ArgumentParser(description="检查记录完整性；可核对当前代码重放结果与原记录是否一致")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--replay", action="store_true", help="恢复初始滤波状态，按顺序重算并对比；代码/依赖变化可能导致差异")
    args = parser.parse_args()
    print(json.dumps(check_recording(args.recording, replay=args.replay), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, cv2.error) as error:
        print(f"检查失败：{error}", file=sys.stderr)
        sys.exit(1)
