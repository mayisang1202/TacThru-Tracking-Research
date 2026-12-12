from functools import cache

import cv2
import numpy as np
from sklearn.neighbors import KDTree
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def marker_lexsort(keypoints, tolerance: float = 5.0):
    """Perform an indirect stable sort on the keypoints so that the keypoints are arranged in rows.

    Args:
        keypoints (np.ndarray): _description_
        tolerance (float, optional): Tolerence in marker positions (px). Defaults to 5.0.
    """
    x_for_sort = np.round(keypoints[:, 0] / tolerance)
    y_for_sort = np.round(keypoints[:, 1] / tolerance)
    sort_indices = np.lexsort((x_for_sort, y_for_sort))
    return keypoints[sort_indices]


class FrameProcessor:
    def __init__(self):
        pass

    def process(self, frame: np.ndarray, ts: float = None) -> dict:
        return {}

    def reset(self, **kwargs) -> None:
        pass

    # @torch.no_grad()
    def __call__(self, frame: np.ndarray) -> dict:
        return self.process(frame)

    @cache
    def get_output_dims(self) -> dict[str, int]:
        res = self.process(np.zeros((400, 400, 3), dtype=np.uint8))
        return {k: v.shape[-1] for k, v in res.items()}


def keypoints_to_array(blobs):
    """OpenCV returns an unusual empty shape; always return float32 (N, 2)."""
    return np.asarray([point.pt for point in blobs], dtype=np.float32).reshape(-1, 2)


def match_keypoints(reference, detected, max_distance):
    """Gated one-to-one assignment, with explicit unmatched slots for every point."""
    reference = np.asarray(reference).reshape(-1, 2)
    detected = np.asarray(detected).reshape(-1, 2)
    indices = np.full(len(reference), -1, dtype=int)
    if not len(reference) or not len(detected):
        return indices, indices >= 0
    distances = cdist(reference, detected)
    # Prefer more valid matches, then minimize distance. Dummy columns allow misses.
    missing_cost = (len(reference) + 1) * (max_distance + 1)
    costs = np.full((len(reference), len(detected) + len(reference)), missing_cost, dtype=np.float64)
    costs[:, : len(detected)] = np.where(distances < max_distance, distances, missing_cost * 2)
    rows, cols = linear_sum_assignment(costs)
    matched = cols < len(detected)
    indices[rows[matched]] = cols[matched]
    return indices, indices >= 0


def get_default_tacthru_tracker(
    *,
    threshold=200,
    threshold_mode="tozero",
    polarity="black",
    min_area=30,
    max_area=400,
    min_distance=0.5,
    min_circularity=None,
    min_inertia_ratio=0.1,
    mask=None,
):
    """Create a configurable blob detector; defaults preserve the original preprocessing."""
    if threshold_mode not in ("tozero", "binary") or polarity not in ("black", "white"):
        raise ValueError("threshold_mode must be tozero/binary; polarity must be black/white")
    if not 0 <= threshold <= 255 or not 0 < min_area < max_area or min_distance <= 0:
        raise ValueError("Invalid detector threshold, area range or min_distance")
    for value in (min_circularity, min_inertia_ratio):
        if value is not None and not 0 < value <= 1:
            raise ValueError("Shape filters must be null or in (0, 1]")
    det_params = cv2.SimpleBlobDetector_Params()
    det_params.filterByConvexity = False
    det_params.filterByColor = True
    det_params.blobColor = 0 if polarity == "black" else 255
    det_params.filterByArea = True
    det_params.minArea = float(min_area)
    det_params.maxArea = float(max_area)
    det_params.minDistBetweenBlobs = float(min_distance)
    det_params.filterByCircularity = min_circularity is not None
    if min_circularity is not None:
        det_params.minCircularity = float(min_circularity)
    det_params.filterByInertia = min_inertia_ratio is not None
    if min_inertia_ratio is not None:
        det_params.minInertiaRatio = float(min_inertia_ratio)
    filter_double_det = cv2.SimpleBlobDetector_create(det_params)

    def double_det_fn(img: np.ndarray):
        res = {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mode = cv2.THRESH_TOZERO if threshold_mode == "tozero" else cv2.THRESH_BINARY
        _, thres = cv2.threshold(gray, threshold, 255, mode)
        thres = cv2.normalize(thres, None, 0, 255, cv2.NORM_MINMAX)

        if mask is not None:
            if mask.shape != gray.shape:
                raise ValueError("Detection mask and frame have different dimensions")
            thres[mask == 0] = 255 - det_params.blobColor

        res["thres"] = thres
        res["blobs"] = filter_double_det.detect(thres)
        return res

    return double_det_fn


class KeypointsKFProcessor(FrameProcessor):
    n_effective_markers: int = 0

    def __init__(
        self,
        ref_marker_pos,
        blob_det: callable = None,
        *,
        max_distance=10,
        state_noise_std=0.105,
        observation_noise_std=0.421,
        sort_tolerance=25,
    ):
        params = np.asarray([max_distance, state_noise_std, observation_noise_std], dtype=float)
        if not np.isfinite(params).all() or np.any(params <= 0):
            raise ValueError("Tracking distance and noise standard deviations must be positive and finite")
        self.x_max_dist = float(max_distance)
        self.state_noise_cov = np.eye(2) * state_noise_std**2
        self.obs_noise_cov = np.eye(2) * observation_noise_std**2
        self.blob_det: callable = get_default_tacthru_tracker() if blob_det is None else blob_det
        ref_marker_pos = self.validate_reference(ref_marker_pos)
        if sort_tolerance is not None:
            if not np.isfinite(sort_tolerance) or sort_tolerance <= 0:
                raise ValueError("sort_tolerance must be positive or None")
            ref_marker_pos = marker_lexsort(ref_marker_pos, tolerance=sort_tolerance)
        self.update_ref_markers(ref_marker_pos)

    @staticmethod
    def validate_reference(points):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Reference points must be a nonempty, finite (N, 2) array")
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Reference contains duplicate points")
        return points.copy()

    def update_ref_markers(self, kpts_ref: np.ndarray):
        self.kpts_ref = self.validate_reference(kpts_ref)
        self.kpts_ref_tree = KDTree(self.kpts_ref, metric="minkowski", p=2)
        self.kpts_buffer = np.zeros_like(self.kpts_ref)
        self.kpts_dist_buffer = np.zeros(len(self.kpts_ref))
        self.kpts_buffer_valid = np.zeros(len(self.kpts_ref), dtype=bool)
        self.marker_id = np.arange(len(self.kpts_ref))

        self.reset()

    def reset(self):
        self.n_kpts = 0
        self.max_n_kpts = len(self.kpts_ref)
        self.marker_arange = np.arange(self.max_n_kpts)

        self.n_effective_markers = 0
        self.valid_mask = np.zeros(self.max_n_kpts, dtype=bool)
        self.kf_x = self.kpts_ref.copy()

        # Pre-allocate buffers for KF
        self.kf_z = self.kpts_ref.copy()
        self.kf_pred = self.kpts_ref.copy()

        self.kf_cov = np.zeros([len(self.kpts_ref), 2, 2], dtype=np.float32)

        self.kf_gain = np.zeros([len(self.kpts_ref), 2, 2], dtype=np.float32)
        self.kf_update = np.zeros_like(self.kf_x)
        self.kf_update_cov = np.zeros([len(self.kpts_ref), 2, 2], dtype=np.float32)

        self.S = np.zeros_like(self.kf_cov)
        self.S_inv = np.zeros_like(self.kf_cov)
        self.innovation = np.zeros_like(self.kf_x)
        self.identity = np.eye(2, dtype=np.float32)[None, :, :]
        self.tmp_cov = np.zeros_like(self.kf_cov)
        self.tmp_update = np.zeros((len(self.kpts_ref), 2, 1), dtype=np.float32)

    def process(self, frame):
        res = self.blob_det(frame)
        blobs = res.pop("blobs")
        all_kpts = keypoints_to_array(blobs)
        indices, valid_mask = match_keypoints(self.kf_x, all_kpts, self.x_max_dist)

        self.n_effective_markers = valid_mask.sum()

        # Prepare measurements
        self.valid_mask = valid_mask
        np.copyto(self.kf_z, self.kf_x)
        self.kf_z[valid_mask] = all_kpts[indices[valid_mask]]

        # Prediction: x_pred = x, P_pred = P + Q
        np.copyto(self.kf_pred, self.kf_x)
        self.kf_cov += self.state_noise_cov

        # S = P_pred + R
        np.add(self.kf_cov, self.obs_noise_cov, out=self.S)

        # Clean inversion
        det = self.S[:, 0, 0] * self.S[:, 1, 1] - self.S[:, 0, 1] * self.S[:, 1, 0]
        # Avoid zero div
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)

        self.S_inv[:, 0, 0] = self.S[:, 1, 1] / det
        self.S_inv[:, 1, 1] = self.S[:, 0, 0] / det
        self.S_inv[:, 0, 1] = -self.S[:, 0, 1] / det
        self.S_inv[:, 1, 0] = -self.S[:, 1, 0] / det

        # K = P_pred @ S_inv
        np.matmul(self.kf_cov, self.S_inv, out=self.kf_gain)

        # for x_update calculation
        np.subtract(self.kf_z, self.kf_pred, out=self.innovation)
        np.matmul(self.kf_gain, self.innovation[..., None], out=self.tmp_update)
        np.add(self.kf_pred, self.tmp_update.squeeze(-1), out=self.kf_update)

        # P_upd = (I - K) P_pred
        np.subtract(self.identity, self.kf_gain, out=self.tmp_cov)
        np.matmul(self.tmp_cov, self.kf_cov, out=self.kf_update_cov)

        # Apply updates
        np.copyto(self.kf_x, self.kf_update)

        # For valid markers, use updated covariance.
        # For invalid markers, keep predicted covariance (which is already in self.kf_cov)
        self.kf_cov[valid_mask] = self.kf_update_cov[valid_mask]

        res.update(
            {
                "marker": self.kf_x.copy(),
                "marker_ref": self.kpts_ref.copy(),
                "all_kpts": all_kpts,
                "displacement": self.kf_x - self.kpts_ref,
                "valid": valid_mask.copy(),
            }
        )

        return res
