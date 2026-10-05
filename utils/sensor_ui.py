"""Shared OpenCV preview and streamed CSV recording."""

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np

from utils.sensor_io import rotate_image


def ensure_gui():
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("没有图形桌面。参考点采集请在本机桌面运行；实时记录可加 --headless --record")


def display_points(points, image_shape, rotation):
    """Rotate display coordinates without changing saved coordinates or rotating text."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y = points[:, 0], points[:, 1]
    height, width = image_shape[:2]
    if rotation == "clockwise_90":
        return np.column_stack([height - 1 - y, x])
    if rotation == "counterclockwise_90":
        return np.column_stack([y, width - 1 - x])
    if rotation == "180":
        return np.column_stack([width - 1 - x, height - 1 - y])
    return points.copy()


def preview_frame(frame, threshold, points, config, lines, *, reference=None, valid=None):
    rotation = config.data["viewer"]["rotation"]
    overlay = rotate_image(frame, rotation).copy()
    points = display_points(points, frame.shape, rotation)
    if reference is not None:
        reference = display_points(reference, frame.shape, rotation)
    if valid is None:
        valid = np.ones(len(points), dtype=bool)
    for index, (point, is_valid) in enumerate(zip(points, valid)):
        x, y = np.rint(point).astype(int)
        color = (0, 255, 0) if is_valid else (0, 0, 255)
        cv2.circle(overlay, (x, y), 5, color, 1)
        cv2.putText(overlay, str(index), (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(overlay, str(index), (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if reference is not None and is_valid:
            start = reference[index]
            end = start + (point - start) * config.data["viewer"]["arrow_scale"]
            cv2.arrowedLine(
                overlay,
                tuple(np.rint(start).astype(int)),
                tuple(np.rint(end).astype(int)),
                (0, 255, 255),
                1,
                tipLength=0.3,
            )
    threshold = cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([overlay, rotate_image(threshold, rotation)])
    width = config.data["viewer"]["image_width"]
    combined = cv2.resize(combined, (width, max(1, round(combined.shape[0] * width / combined.shape[1]))))
    banner = np.zeros((30 * len(lines) + 10, width, 3), dtype=np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(banner, line, (10, 25 + 30 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.vstack([banner, combined])


class DisplacementRecorder:
    """One CSV row per marker per frame. Invalid displacement fields are empty."""

    def __init__(self, config, preprocessor, reference, reference_metadata):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = config.output_dir / stamp
        self.path.mkdir(parents=True, exist_ok=False)
        metadata = {
            "units": "pixels",
            "coordinate_axes": "x right, y down in processed tracking image",
            "timestamp": "host Unix nanoseconds after cap.read(); not camera exposure time",
            "invalid_values": "x/y hold the filter state; dx/dy/magnitude are empty when valid=0",
            "geometry": preprocessor.geometry,
            "config": config.data,
            "reference_metadata": reference_metadata,
        }
        (self.path / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        np.save(self.path / "reference_px.npy", reference)
        self.stream = (self.path / "displacements.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(
            [
                "frame",
                "timestamp_ns",
                "elapsed_s",
                "marker_id",
                "valid",
                "x_px",
                "y_px",
                "dx_px",
                "dy_px",
                "magnitude_px",
            ]
        )
        self.start_ns = None
        self.last_flush = time.monotonic()

    def write(self, frame_index, timestamp_ns, monotonic_ns, result):
        if self.start_ns is None:
            self.start_ns = monotonic_ns
        elapsed = (monotonic_ns - self.start_ns) / 1e9
        for index, (point, delta, valid) in enumerate(zip(result["marker"], result["displacement"], result["valid"])):
            values = [*delta, float(np.linalg.norm(delta))] if valid else ["", "", ""]
            self.writer.writerow([frame_index, timestamp_ns, elapsed, index, int(valid), *point, *values])
        if time.monotonic() - self.last_flush >= 1:
            self.stream.flush()
            self.last_flush = time.monotonic()

    def close(self):
        self.stream.close()
