"""Local-threshold detection and detector selection for live tracking and replay."""

import cv2
import numpy as np

from utils.sensor_io import crop_coords, make_detector


def make_tracking_detector(config, preprocessor, spec):
    """Use the same detector settings for capture and recorded-state replay."""
    if spec == {"name": "baseline"}:
        return make_detector(config, preprocessor)
    if isinstance(spec, dict) and spec.get("name") == "adaptive":
        if type(spec.get("c")) in (int, float) and "block_size" in spec:
            return make_adaptive_detector(config, preprocessor, block_size=spec["block_size"], c=spec["c"])
    raise ValueError(f"未知检测器或参数不完整：{spec}")


def make_adaptive_detector(config, preprocessor, *, block_size=31, c=5.0):
    """Gaussian local binary threshold + the baseline's blob filters and ROI.

    Pixels above their Gaussian-weighted local mean minus C become white.
    There is no extra contrast normalization, morphology, or tracking change.
    """
    if type(block_size) is not int or block_size < 3 or block_size % 2 != 1:
        raise ValueError("block_size 必须是至少为 3 的奇整数")
    if isinstance(c, bool) or not np.isfinite(c):
        raise ValueError("C 必须是有限数值")
    options = config.data["detection"]
    polarity = options["polarity"]
    if polarity not in ("black", "white"):
        raise ValueError("polarity 必须是 black 或 white")
    values = [options["min_area"], options["max_area"], options["min_distance"]]
    if not np.isfinite(values).all() or not 0 < values[0] < values[1] or values[2] <= 0:
        raise ValueError("面积范围和最小间距必须有效")
    for name in ("min_circularity", "min_inertia_ratio"):
        value = options[name]
        if value is not None and (not np.isfinite(value) or not 0 < value <= 1):
            raise ValueError(f"{name} 必须为空或在 (0,1] 内")

    # Keep all explicit SimpleBlobDetector settings identical to the original.
    params = cv2.SimpleBlobDetector_Params()
    params.filterByConvexity = False
    params.filterByColor = True
    params.blobColor = 0 if polarity == "black" else 255
    params.filterByArea = True
    params.minArea = float(options["min_area"])
    params.maxArea = float(options["max_area"])
    params.minDistBetweenBlobs = float(options["min_distance"])
    params.filterByCircularity = options["min_circularity"] is not None
    if params.filterByCircularity:
        params.minCircularity = float(options["min_circularity"])
    params.filterByInertia = options["min_inertia_ratio"] is not None
    if params.filterByInertia:
        params.minInertiaRatio = float(options["min_inertia_ratio"])
    detector = cv2.SimpleBlobDetector_create(params)

    mask = preprocessor.valid_mask.copy()
    if options["roi"] is not None:
        x1, y1, x2, y2 = crop_coords(options["roi"], preprocessor.output_size, "detection.roi")
        roi = np.zeros_like(mask)
        roi[y1:y2, x1:x2] = 255
        mask &= roi
    if not mask.any():
        raise ValueError("detection.roi 中没有有效图像")

    def detect(frame):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("检测输入必须是 uint8 BGR 三通道图像")
        if frame.shape[:2] != mask.shape:
            raise ValueError("Detection mask and frame have different dimensions")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thresholded = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, float(c)
        )
        thresholded[mask == 0] = 255 - params.blobColor
        return {"thres": thresholded, "blobs": detector.detect(thresholded)}

    return detect
