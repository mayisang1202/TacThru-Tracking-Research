"""Collect and persist an unloaded marker reference with its image geometry."""

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from utils.proc_utils import KeypointsKFProcessor, marker_lexsort, match_keypoints


class ReferenceCollector:
    def __init__(self, config):
        self.expected = config.num_kpts
        self.options = config.data["reference"]
        self.sort_tolerance = config.data["tracking"]["sort_tolerance"]
        self.samples = []
        self.attempts = 0
        self.reason = ""

    @property
    def ready(self):
        return len(self.samples) >= self.options["sample_frames"]

    @property
    def exhausted(self):
        return self.attempts >= self.options["max_attempts"] and not self.ready

    def add(self, points):
        if self.ready or self.exhausted:
            return False
        self.attempts += 1
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if len(points) != self.expected:
            self.reason = f"Count mismatch: {len(points)}/{self.expected}"
            return False
        if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
            self.reason = "Invalid or duplicate detections"
            return False
        if not self.samples:
            ordered = marker_lexsort(points, self.sort_tolerance)
        else:
            indices, valid = match_keypoints(self.samples[0], points, self.options["match_distance"])
            if not valid.all():
                self.reason = "Markers moved too far; keep sensor unloaded and still"
                return False
            ordered = points[indices]
        self.samples.append(ordered.copy())
        self.reason = "Accepted"
        return True

    def finish(self):
        if not self.ready:
            raise ValueError("有效参考帧不足，尚不能保存")
        samples = np.stack(self.samples)
        points = np.median(samples, axis=0).astype(np.float32)
        jitter = np.max(np.linalg.norm(samples - points[None], axis=-1), axis=0)
        if np.any(jitter > self.options["max_jitter"]):
            raise ValueError(
                f"采集不稳定：最大位置偏差 {jitter.max():.2f}px，"
                f"允许 {self.options['max_jitter']:.2f}px；请保持无接触并重新采集"
            )
        return points, jitter


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_reference(config, preprocessor, points, jitter, frame, *, overwrite=False):
    path = config.reference_path
    if path.exists() and not overwrite:
        raise FileExistsError(f"参考点已存在：{path}；如需重新采集，请使用 --overwrite")
    points = KeypointsKFProcessor.validate_reference(points)
    if len(points) != config.num_kpts:
        raise ValueError("参考点数量与 num_kpts 不一致")
    metadata = {
        "version": 1,
        "units": "pixels",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sensor_name": config.data["name"],
        "signature": preprocessor.signature,
        "geometry": preprocessor.geometry,
        "sample_frames": config.data["reference"]["sample_frames"],
        "jitter_measured": config.data["reference"]["sample_frames"] > 1,
        "config": config.data,
        "opencv_version": cv2.__version__,
    }
    preview = frame.copy()
    for index, point in enumerate(points):
        x, y = np.rint(point).astype(int)
        cv2.circle(preview, (x, y), 6, (0, 255, 0), 1)
        cv2.putText(preview, str(index), (x + 7, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    ok, encoded = cv2.imencode(".png", preview)
    if not ok:
        raise OSError("无法保存参考图像")
    atomic_write(path.with_suffix(".png"), lambda stream: stream.write(encoded.tobytes()))
    atomic_write(
        path,
        lambda stream: np.savez_compressed(
            stream, points=points, jitter_px=jitter, metadata=np.asarray(json.dumps(metadata, ensure_ascii=False))
        ),
    )
    return path


def load_reference(config, preprocessor):
    path = config.reference_path
    if not path.exists():
        raise FileNotFoundError(f"没有参考点：{path}；请先运行 scripts/capture_reference.py")
    try:
        with np.load(path, allow_pickle=False) as archive:
            points = KeypointsKFProcessor.validate_reference(archive["points"])
            metadata = json.loads(str(archive["metadata"].item()))
    except (ValueError, KeyError, EOFError) as error:
        raise ValueError(f"参考点文件格式无效：{path}；请重新采集") from error
    if not isinstance(metadata, dict) or metadata.get("version") != 1 or metadata.get("units") != "pixels":
        raise ValueError("不支持的参考点格式或坐标单位；请重新采集")
    if metadata.get("signature") != preprocessor.signature or metadata.get("sensor_name") != config.data["name"]:
        raise ValueError("参考点与当前传感器/预处理配置不一致，请用当前配置重新采集参考点")
    if len(points) != config.num_kpts:
        raise ValueError(f"参考点有 {len(points)} 个，配置 num_kpts={config.num_kpts}；请检查配置或重新采集")
    width, height = preprocessor.output_size
    if np.any(points < 0) or np.any(points[:, 0] >= width) or np.any(points[:, 1] >= height):
        raise ValueError("参考点超出当前图像范围；请重新采集")
    return points, metadata
