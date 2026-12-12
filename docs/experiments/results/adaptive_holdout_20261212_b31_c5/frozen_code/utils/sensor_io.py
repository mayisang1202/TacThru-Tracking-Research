"""Shared configuration, capture and image geometry for standalone sensors."""

import json
import warnings
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from utils.proc_utils import get_default_tacthru_tracker


OPENCV_DISTORTION_ORDER = [
    "k1",
    "k2",
    "p1",
    "p2",
    "k3",
    "k4",
    "k5",
    "k6",
    "s1",
    "s2",
    "s3",
    "s4",
    "tauX",
    "tauY",
]
ROTATIONS = {
    "none": None,
    "clockwise_90": cv2.ROTATE_90_CLOCKWISE,
    "counterclockwise_90": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}


def read_yaml(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f"YAML 格式错误：{path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"配置文件必须包含字段和值：{path}")
    return value


def positive(value, name, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是正数")
    if not np.isfinite(value) or value <= 0 or (integer and int(value) != value):
        raise ValueError(f"{name} 必须是正{'整数' if integer else '数'}")
    return int(value) if integer else float(value)


class SensorConfig:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = read_yaml(self.path)
        for key in ("name", "camera_path", "raw_w", "raw_h", "fps", "num_kpts"):
            if key not in self.data:
                raise ValueError(f"传感器配置缺少 {key}：{self.path}")
        self.raw_size = tuple(positive(self.data[key], key, True) for key in ("raw_w", "raw_h"))
        self.fps = positive(self.data["fps"], "fps")
        self.num_kpts = positive(self.data["num_kpts"], "num_kpts", True)
        defaults = {
            "camera": {
                "undistort": True,
                "alpha": 0.0,
                "crop": [0, 0, *self.raw_size],
                "resize": None,
                "rotation": "none",
            },
            "detection": {
                "threshold": 200,
                "threshold_mode": "tozero",
                "polarity": "black",
                "min_area": 30,
                "max_area": 400,
                "min_distance": 0.5,
                "min_circularity": None,
                "min_inertia_ratio": 0.1,
                "roi": None,
            },
            "tracking": {
                "reference_path": "../../data/standalone/reference.npz",
                "max_distance": 10,
                "state_noise_std": 0.105,
                "observation_noise_std": 0.421,
                "sort_tolerance": 25,
            },
            "reference": {"sample_frames": 60, "max_attempts": 300, "match_distance": 5, "max_jitter": 1.5},
            "viewer": {"image_width": 960, "rotation": "none", "arrow_scale": 4.0},
            "recording": {"output_dir": "../../data/standalone/recordings"},
        }
        for section, values in defaults.items():
            overrides = self.data.get(section, {})
            if not isinstance(overrides, dict):
                raise ValueError(f"{section} 必须是配置字段集合")
            self.data[section] = {**values, **overrides}
        for section in ("camera", "viewer"):
            rotation = str(self.data[section]["rotation"])
            if rotation not in ROTATIONS:
                raise ValueError(f"{section}.rotation 必须是 {list(ROTATIONS)} 中的一项")
            self.data[section]["rotation"] = rotation
        for key in ("sample_frames", "max_attempts"):
            positive(self.data["reference"][key], f"reference.{key}", True)
        if self.data["reference"]["max_attempts"] < self.data["reference"]["sample_frames"]:
            raise ValueError("reference.max_attempts 不得小于 sample_frames")
        for key in ("match_distance", "max_jitter"):
            positive(self.data["reference"][key], f"reference.{key}")
        for key in ("max_distance", "state_noise_std", "observation_noise_std", "sort_tolerance"):
            positive(self.data["tracking"][key], f"tracking.{key}")
        self.data["viewer"]["image_width"] = positive(self.data["viewer"]["image_width"], "viewer.image_width", True)
        positive(self.data["viewer"]["arrow_scale"], "viewer.arrow_scale")
        self.reference_path = self.resolve(self.data["tracking"]["reference_path"])
        if self.reference_path.suffix != ".npz":
            raise ValueError("tracking.reference_path 必须以 .npz 结尾")
        self.output_dir = self.resolve(self.data["recording"]["output_dir"])

    def resolve(self, value):
        path = Path(value).expanduser()
        return (self.path.parent / path).resolve() if not path.is_absolute() else path

    def tracker_kwargs(self):
        return {key: self.data["tracking"][key] for key in ("max_distance", "state_noise_std", "observation_noise_std")}


def crop_coords(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} 必须是 [x1, y1, x2, y2]")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        raise ValueError(f"{name} 的坐标必须是整数")
    x1, y1, x2, y2 = value
    if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError(f"{name}={value} 超出图像范围 {size}")
    return list(value)


def rotate_image(image, rotation):
    code = ROTATIONS[rotation]
    return image if code is None else cv2.rotate(image, code)


class FramePreprocessor:
    """Raw BGR -> undistort -> crop -> resize -> tracking rotation."""

    def __init__(self, config):
        self.raw_size = config.raw_size
        camera = config.data["camera"]
        self.crop = crop_coords(camera["crop"], self.raw_size, "camera.crop")
        self.resize = camera["resize"]
        if self.resize is not None:
            if not isinstance(self.resize, list) or len(self.resize) != 2:
                raise ValueError("camera.resize 必须为 null 或 [width, height]")
            self.resize = [positive(v, "camera.resize", True) for v in self.resize]
        self.rotation = camera["rotation"]
        if not isinstance(camera["undistort"], bool):
            raise ValueError("camera.undistort 必须为 true 或 false")
        self.map_x = self.map_y = None
        self.geometry = {
            "raw_size": list(self.raw_size),
            "crop": self.crop,
            "resize": self.resize,
            "rotation": self.rotation,
            "undistort": camera["undistort"],
        }
        raw_mask = np.full(self.raw_size[::-1], 255, dtype=np.uint8)
        if camera["undistort"]:
            if not config.data.get("intrinsics_path"):
                raise ValueError("启用 camera.undistort 时必须提供 intrinsics_path")
            intrinsics = read_yaml(config.resolve(config.data["intrinsics_path"]))
            required = ("image_width", "image_height", "K", "D", "model", "distortion_model")
            if any(key not in intrinsics for key in required):
                raise ValueError(f"标定文件需要包含：{required}")
            if (intrinsics["image_width"], intrinsics["image_height"]) != self.raw_size:
                raise ValueError("标定分辨率与 raw_w/raw_h 不一致；请使用匹配的标定文件")
            model = intrinsics["model"]
            K = np.asarray(intrinsics["K"], dtype=np.float64)
            D = np.asarray(intrinsics["D"], dtype=np.float64).reshape(-1)
            if (
                K.shape != (3, 3)
                or not np.isfinite(K).all()
                or K[0, 0] <= 0
                or K[1, 1] <= 0
                or not np.allclose(K[2], [0, 0, 1])
                or not np.isfinite(D).all()
            ):
                raise ValueError("标定文件中的 K 或 D 无效")
            if model == "fisheye":
                order = ["k1", "k2", "k3", "k4"]
                valid_lengths = (4,)
            elif model in ("standard", "rational", "thinprism", "tilted"):
                order = OPENCV_DISTORTION_ORDER[: len(D)]
                valid_lengths = (4, 5, 8, 12, 14)
            else:
                raise ValueError(f"不支持的相机模型：{model}")
            if len(D) not in valid_lengths or intrinsics["distortion_model"] != order:
                raise ValueError(f"D 必须按 OpenCV 顺序保存；当前长度为 {len(D)}，应有名称 {order}")
            alpha = camera["alpha"]
            if not isinstance(alpha, (int, float)) or not 0 <= alpha <= 1:
                raise ValueError("camera.alpha 必须在 [0, 1] 内")
            if model == "fisheye":
                new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                    K, D, self.raw_size, np.eye(3), balance=alpha
                )
                self.map_x, self.map_y = cv2.fisheye.initUndistortRectifyMap(
                    K, D, np.eye(3), new_K, self.raw_size, cv2.CV_32FC1
                )
            else:
                new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, self.raw_size, alpha, self.raw_size)
                self.map_x, self.map_y = cv2.initUndistortRectifyMap(K, D, None, new_K, self.raw_size, cv2.CV_32FC1)
            if not np.isfinite(self.map_x).all() or not np.isfinite(self.map_y).all():
                raise ValueError("标定参数生成了无效去畸变映射")
            raw_mask = cv2.remap(raw_mask, self.map_x, self.map_y, cv2.INTER_LINEAR)
            raw_mask = np.where(raw_mask == 255, 255, 0).astype(np.uint8)
            self.geometry.update(model=model, K=K.tolist(), D=D.tolist(), alpha=alpha, new_K=new_K.tolist())
        self.valid_mask = self._finish(raw_mask, cv2.INTER_NEAREST)
        self.output_size = (self.valid_mask.shape[1], self.valid_mask.shape[0])
        if not np.any(self.valid_mask):
            raise ValueError("预处理后没有有效图像区域，请检查标定和裁剪参数")
        self.geometry["output_size"] = list(self.output_size)
        # Canonical JSON makes reference checks independent of YAML formatting and file location.
        self.signature = json.dumps(self.geometry, sort_keys=True, separators=(",", ":"))

    def _finish(self, image, interpolation):
        x1, y1, x2, y2 = self.crop
        image = image[y1:y2, x1:x2]
        if self.resize is not None:
            image = cv2.resize(image, tuple(self.resize), interpolation=interpolation)
        return rotate_image(image, self.rotation)

    def __call__(self, frame):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("相机必须提供 uint8 BGR 三通道图像")
        if (frame.shape[1], frame.shape[0]) != self.raw_size:
            raise ValueError(f"实际图像为 {frame.shape[1]}x{frame.shape[0]}，配置/标定为 {self.raw_size}")
        if self.map_x is not None:
            frame = cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR)
        return self._finish(frame, cv2.INTER_LINEAR)


def make_detector(config, preprocessor):
    options = config.data["detection"].copy()
    roi = options.pop("roi")
    mask = preprocessor.valid_mask.copy()
    if roi is not None:
        x1, y1, x2, y2 = crop_coords(roi, preprocessor.output_size, "detection.roi")
        roi_mask = np.zeros_like(mask)
        roi_mask[y1:y2, x1:x2] = 255
        mask &= roi_mask
    if not mask.any():
        raise ValueError("detection.roi 中没有有效图像")
    try:
        return get_default_tacthru_tracker(**options, mask=mask)
    except TypeError as error:
        raise ValueError(f"detection 配置字段不正确：{error}") from error


class SensorCamera:
    """Context-managed OpenCV camera, also accepting video files for offline checks."""

    def __init__(self, config):
        source = config.data["camera_path"]
        if not isinstance(source, (str, int)) or isinstance(source, bool):
            raise ValueError("camera_path 必须为设备路径、整数编号或视频文件路径")
        if isinstance(source, str) and not Path(source).is_absolute():
            source = str(config.resolve(source))
        self.source = source
        self.is_video = isinstance(source, str) and Path(source).is_file()
        self.config = config
        self.cap = None

    def __enter__(self):
        backend = (
            cv2.CAP_V4L2
            if sys.platform.startswith("linux") and not self.is_video
            else cv2.CAP_ANY
        )
        self.cap = cv2.VideoCapture(self.source, backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError(f"无法打开相机 {self.source}；请检查设备路径、权限及是否被其他程序占用")
        try:
            if not self.is_video:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.raw_size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.raw_size[1])
                self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                controls = {
                    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
                    "exposure": cv2.CAP_PROP_EXPOSURE,
                    "brightness": cv2.CAP_PROP_BRIGHTNESS,
                }
                for key, prop in controls.items():
                    value = self.config.data["camera"].get(key)
                    if value is not None and not self.cap.set(prop, float(value)):
                        warnings.warn(f"相机未接受 {key}={value}；请在驱动/相机工具中设置", stacklevel=2)
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            print(f"视频源：{self.source}；驱动报告帧率：{fps:g} FPS（实际帧尺寸将在取图时检查）")
            if not self.is_video and abs(fps - self.config.fps) > 1:
                warnings.warn(f"相机未达到配置帧率 {self.config.fps:g} FPS", stacklevel=2)
            return self
        except Exception:
            self.cap.release()
            raise

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.is_video:
                return None
            raise OSError("相机取帧失败；请检查连接后重新启动")
        return frame

    def __exit__(self, *_):
        self.cap.release()
