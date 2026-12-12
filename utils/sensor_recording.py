"""Lossless experiment recording. frames.csv is the committed frame index."""

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def source_snapshot(destination):
    root = Path(__file__).resolve().parents[1]
    names = [
        "scripts/sensor_live.py", "utils/proc_utils.py", "utils/sensor_io.py",
        "utils/sensor_reference.py", "utils/sensor_ui.py", "utils/sensor_recording.py",
        "utils/sensor_adaptive_detection.py",
    ]
    hashes = {}
    for name in names:
        data = (root / name).read_bytes()
        target = destination / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    git = {}
    for key, args in (("head", ["rev-parse", "HEAD"]), ("status", ["status", "--porcelain"])):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=3,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            )
            git[key] = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            git[key] = None
    versions = {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}
    for package in ("scipy", "scikit-learn", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"git": git, "source_sha256": hashes, "versions": versions}


class ExperimentRecorder:
    """Synchronous PNG recording: no silent drops, no tracker resets on R."""

    def __init__(self, config, preprocessor, reference, reference_metadata, tracker, *, detector_spec=None):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = config.output_dir / stamp
        self.path.mkdir(parents=True, exist_ok=False)
        self.streams = []
        self.count = 0
        self.start_ns = None
        self.last_frame = None
        self.closed = False
        self.failed = False
        self.raw_size = tuple(config.raw_size)
        self.marker_count = len(reference)
        self.slow_writes = 0
        self.period_ms = 1000 / config.fps
        self.metadata = {
            "recording_version": 1, "status": "recording", "committed_frames": 0,
            "units": "pixels", "coordinate_axes": "x right, y down in processed tracking image",
            "raw_images": "lossless PNG of decoded uint8 BGR cap.read output, before preprocessing/overlays",
            "timestamp": "host Unix and monotonic nanoseconds after cap.read; not exposure timestamps",
            "frame_index": "frame is live-loop index; record_index is zero-based within this recording",
            "invalid_values": "x/y hold filter state; dx/dy/magnitude empty when valid=0",
            "candidate_id": "local per-frame index, NOT a persistent physical marker ID",
            "timing": {
                "processing_ms": "preprocess_ms + tracking_ms; excludes capture, UI, recording",
                "tracking_ms": "detection + assignment + Kalman filtering",
                "write_ms": "PNG encoding/write plus result CSV writes/flush; excludes frames.csv commit",
            },
            "geometry": preprocessor.geometry, "config": config.data,
            "detector": dict(detector_spec) if detector_spec is not None else {"name": "baseline"},
            "reference_metadata": reference_metadata,
            "initial_state": "initial_tracker.npz is state BEFORE first recorded frame",
            "configured_fps": config.fps,
        }
        try:
            write_json(self.path / "metadata.json", self.metadata)
            (self.path / "raw").mkdir()
            np.save(self.path / "reference_px.npy", reference)
            np.savez_compressed(self.path / "initial_tracker.npz", kf_x=tracker.kf_x, kf_cov=tracker.kf_cov)
            (self.path / "config.yaml").write_bytes(config.path.read_bytes())
            (self.path / "reference.npz").write_bytes(config.reference_path.read_bytes())
            preview = config.reference_path.with_suffix(".png")
            if preview.exists():
                (self.path / "reference.png").write_bytes(preview.read_bytes())
            if config.data["camera"]["undistort"]:
                (self.path / "intrinsics.yaml").write_bytes(config.resolve(config.data["intrinsics_path"]).read_bytes())
            self.metadata["provenance"] = source_snapshot(self.path)
            write_json(self.path / "metadata.json", self.metadata)
            self.frames = self._csv("frames.csv", [
                "record_index", "frame", "timestamp_ns", "monotonic_ns", "elapsed_s", "raw_file",
                "sha256", "candidate_count", "valid_count", "preprocess_ms", "tracking_ms", "processing_ms", "write_ms",
            ])
            self.displacements = self._csv("displacements.csv", [
                "frame", "timestamp_ns", "elapsed_s", "marker_id", "valid", "x_px", "y_px",
                "dx_px", "dy_px", "magnitude_px", "record_index",
            ])
            self.candidates = self._csv("candidates.csv", ["record_index", "frame", "candidate_id", "x_px", "y_px"])
            self.events = self._csv("events.csv", [
                "record_index", "frame", "frame_timestamp_ns", "event_timestamp_ns", "event_monotonic_ns", "label",
            ])
        except BaseException:
            self.close(complete=False)
            raise

    def _csv(self, name, columns):
        stream = (self.path / name).open("w", newline="", encoding="utf-8")
        self.streams.append(stream)
        writer = csv.writer(stream)
        writer.writerow(columns)
        stream.flush()
        return writer

    def write(self, frame_index, timestamp_ns, monotonic_ns, raw, result, *, preprocess_ms, tracking_ms):
        if self.closed or self.failed:
            raise ValueError("Recorder is closed or failed")
        try:
            self._write(frame_index, timestamp_ns, monotonic_ns, raw, result, preprocess_ms, tracking_ms)
        except BaseException:
            self.failed = True
            raise

    def _write(self, frame_index, timestamp_ns, monotonic_ns, raw, result, preprocess_ms, tracking_ms):
        started = time.perf_counter_ns()
        if raw.dtype != np.uint8 or raw.shape != (self.raw_size[1], self.raw_size[0], 3):
            raise ValueError("Raw frame does not match configured uint8 BGR geometry")
        if self.last_frame is not None and (frame_index <= self.last_frame[1] or monotonic_ns < self.last_frame[3]):
            raise ValueError("Frame indices must increase and monotonic timestamps must not decrease")
        for key, shape in (("marker", (self.marker_count, 2)), ("displacement", (self.marker_count, 2)),
                           ("valid", (self.marker_count,))):
            if np.asarray(result[key]).shape != shape:
                raise ValueError(f"Invalid result shape: {key}")
        candidates = np.asarray(result["all_kpts"])
        if candidates.ndim != 2 or candidates.shape[1] != 2 or not np.isfinite(candidates).all():
            raise ValueError("Invalid candidate coordinates")
        if not np.isfinite([preprocess_ms, tracking_ms]).all() or min(preprocess_ms, tracking_ms) < 0:
            raise ValueError("Invalid processing timings")
        ok, encoded = cv2.imencode(".png", raw, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError("PNG encoding failed; recording stopped")
        data = encoded.tobytes()
        relative = f"raw/{self.count:08d}.png"
        target = self.path / relative
        temporary = target.with_suffix(".png.tmp")
        temporary.write_bytes(data)
        os.replace(temporary, target)
        if self.start_ns is None:
            self.start_ns = monotonic_ns
        elapsed = (monotonic_ns - self.start_ns) / 1e9
        for i, (point, delta, valid) in enumerate(zip(result["marker"], result["displacement"], result["valid"])):
            values = [*delta, float(np.linalg.norm(delta))] if valid else ["", "", ""]
            self.displacements.writerow([frame_index, timestamp_ns, elapsed, i, int(valid), *point, *values, self.count])
        for i, point in enumerate(candidates):
            self.candidates.writerow([self.count, frame_index, i, *point])
        for stream in self.streams:
            stream.flush()
        write_ms = (time.perf_counter_ns() - started) / 1e6
        self.frames.writerow([
            self.count, frame_index, timestamp_ns, monotonic_ns, elapsed, relative,
            hashlib.sha256(data).hexdigest(), len(candidates), int(np.count_nonzero(result["valid"])),
            preprocess_ms, tracking_ms, preprocess_ms + tracking_ms, write_ms,
        ])
        self.streams[0].flush()
        self.last_frame = (self.count, frame_index, timestamp_ns, monotonic_ns)
        self.count += 1
        if write_ms > self.period_ms:
            self.slow_writes += 1
            if self.slow_writes == 1:
                print("提示：保存单帧耗时超过配置帧间隔；请检查实际采集间隔，录制可能降低帧率。")

    def mark_event(self, label):
        if self.closed or self.failed or self.last_frame is None:
            raise ValueError("An event needs an active recording with a saved frame")
        index, frame, timestamp, _ = self.last_frame
        self.events.writerow([index, frame, timestamp, time.time_ns(), time.monotonic_ns(), label])
        self.streams[-1].flush()

    def close(self, *, complete=True):
        if self.closed:
            return
        self.closed = True
        close_error = None
        for stream in self.streams:
            try:
                stream.close()
            except OSError as error:
                close_error = error
        self.metadata.update(
            status="complete" if complete and not self.failed and close_error is None else "interrupted",
            committed_frames=self.count, slow_image_writes=self.slow_writes,
            closed_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(self.path / "metadata.json", self.metadata)
        if close_error is not None:
            raise close_error
