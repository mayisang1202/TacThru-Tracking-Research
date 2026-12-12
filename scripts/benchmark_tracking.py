"""Paired offline tracking benchmark on the 23 registered formal recordings."""

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_adaptive_recording import METHODS, compare_recording, file_hashes, read_rows, write_csv, write_json
from utils import proc_utils
from utils.sensor_adaptive_detection import make_adaptive_detector
from utils.sensor_io import FramePreprocessor, SensorConfig, make_detector

RESULTS = ROOT / "docs/experiments/results"
RAW = ROOT / "data/standalone/recordings"
BOUNDARIES = RESULTS / "automatic_20261213/boundaries"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recordings():
    for i, folder in enumerate(("20261209T103805_435217Z", "20261209T103854_548159Z",
                                "20261209T103919_039883Z"), 1):
        yield f"B01-{i}", RAW / folder, None
    for group in ("DS01", "P01", "LD01-S", "LD01-F"):
        directory = BOUNDARIES if group.startswith("LD") else RESULTS / "visual_boundaries"
        for i in range(1, 6):
            clip = f"{group}-{i}"
            spec = read_json(directory / f"{clip}.json")
            if spec["experiment_id"] != clip:
                raise ValueError(clip)
            yield clip, RAW / spec["recording"], spec


def replay(output):
    if output.is_relative_to(ROOT / "data"):
        raise ValueError("Use a new directory outside data/")
    for clip, recording, spec in recordings():
        print(clip, recording.name, flush=True)
        role = "holdout" if clip.startswith(("DS", "P")) and int(clip[-1]) >= 3 else "development"
        compare_recording(recording, output / clip, phase_spec=spec, repeats=3,
                          audit_coordinate_drift=not clip.startswith("LD"), evaluation_role=role)


# Temporary probes only in the single-threaded offline process. Keep the actual
# OpenCV operations, assignment and filter unchanged, including the no-blob path.
STAGES = ("gray", "threshold", "normalize", "blob", "to_array", "match", "filter_output", "other")


@contextmanager
def probes():
    spans = {}

    def wrap(key, function):
        def timed(*args, **kwargs):
            start = perf_counter_ns()
            result = function(*args, **kwargs)
            end = perf_counter_ns()
            if key in spans:
                raise RuntimeError(f"Unexpected second {key} call")
            spans[key] = (start, end)
            return result
        return timed

    create = cv2.SimpleBlobDetector_create

    class Blob:
        def __init__(self, *args, **kwargs):
            self.detect = wrap("blob", create(*args, **kwargs).detect)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cv2, "SimpleBlobDetector_create", Blob))
        for module, name, key in ((cv2, "cvtColor", "gray"), (cv2, "threshold", "threshold"),
                                  (cv2, "adaptiveThreshold", "threshold"), (cv2, "normalize", "normalize"),
                                  (proc_utils, "keypoints_to_array", "to_array"),
                                  (proc_utils, "match_keypoints", "match")):
            stack.enter_context(patch.object(module, name, wrap(key, getattr(module, name))))
        yield spans


def timed_track(tracker, processed, method, spans):
    spans.clear()
    start = perf_counter_ns()
    result = tracker(processed)
    end = perf_counter_ns()
    measured = {key: b - a for key, (a, b) in spans.items()}
    if method == "adaptive":
        if "normalize" in measured:
            raise RuntimeError("Unexpected normalization")
        measured["normalize"] = 0
    measured["filter_output"] = end - spans["match"][1]
    measured["other"] = end - start - sum(measured.values())
    if measured.keys() != set(STAGES) or min(measured.values()) < 0:
        raise RuntimeError(f"Unexpected timing breakdown {measured}")
    return result, {**{k: measured[k] for k in STAGES}, "tracking": end - start}


def update_digest(digest, marker, valid, candidates):
    # Include the per-frame candidate count and order. CSV values round-trip
    # losslessly to the tracker output dtype.
    for array, dtype in ((marker, "<f4"), (valid, "?"), ([len(candidates)], "<i4"), (candidates, "<f4")):
        digest.update(np.asarray(array, dtype=dtype).tobytes())


def profile_clip(clip, recording, output):
    source = file_hashes(recording)
    meta = read_json(recording / "metadata.json")
    config_data = meta["config"]
    config_data["tracking"]["reference_path"] = str(recording / "reference.npz")
    if config_data["camera"]["undistort"]:
        config_data["intrinsics_path"] = str(recording / "intrinsics.yaml")
    reference = np.load(recording / "reference_px.npy", allow_pickle=False)
    with np.load(recording / "initial_tracker.npz", allow_pickle=False) as saved:
        initial, covariance = saved["kf_x"], saved["kf_cov"]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "config.yaml"
        path.write_text(yaml.safe_dump(config_data), encoding="utf-8")
        config = SensorConfig(path)
        preprocess = FramePreprocessor(config)
    if preprocess.geometry != meta["geometry"]:
        raise ValueError("Preprocessing geometry changed")
    # Hold just one clip in RAM. Exclude decoding, state reset and validation.
    frames = read_rows(recording / "frames.csv")
    images = [cv2.imread(str(recording / row["raw_file"])) for row in frames]
    rows, digests = [], []
    dark = []

    def new_trackers():
        trackers = {}
        for method, detector in zip(METHODS, (make_detector(config, preprocess),
                                               make_adaptive_detector(config, preprocess, block_size=31, c=5.0))):
            tracker = proc_utils.KeypointsKFProcessor(reference, detector, sort_tolerance=None,
                                                      **config.tracker_kwargs())
            np.copyto(tracker.kf_x, initial)
            np.copyto(tracker.kf_cov, covariance)
            trackers[method] = tracker
        return trackers

    with probes() as spans:
        warm = preprocess(images[0])
        for method, tracker in new_trackers().items():
            timed_track(tracker, warm, method, spans)
        for run in range(3):
            trackers = new_trackers()
            digest = {name: hashlib.sha256() for name in METHODS}
            for i, image in enumerate(images):
                start = perf_counter_ns()
                processed = preprocess(image)
                pre = perf_counter_ns() - start
                for order, name in enumerate(METHODS if (run + i) % 2 == 0 else METHODS[::-1]):
                    result, stages = timed_track(trackers[name], processed, name, spans)
                    rows.append(dict(run=run + 1, record_index=i, method=name, order=order + 1,
                                     preprocess=pre, **stages, processing=pre + stages["tracking"]))
                    update_digest(digest[name], result["marker"], result["valid"], result["all_kpts"])
                if run == 0 and clip.startswith("LD"):
                    dark.append(processed[80:400, 185:520].sum(axis=2, dtype=np.int16))
            digests.append({name: d.hexdigest() for name, d in digest.items()})
            if digests[-1] != digests[0]:
                raise ValueError(f"{clip} repeat output differs")
    if file_hashes(recording) != source:
        raise ValueError("Recording changed")
    if dark:
        from docs.experiments.results.LD01_pilot.audit_motion import cores
        xy = cores(dark, reference - [185, 80], 85) + [185, 80]
        np.savez_compressed(output / f"{clip}_cores.npz", xy=xy)
    write_csv(output / f"{clip}.csv", rows)
    write_json(output / f"{clip}.json", dict(sha256=digests, source=source, units="ns", frames=len(images),
                                            opencv_threads=cv2.getNumThreads(), opencv=cv2.__version__))


def profile(output):
    if output.is_relative_to(ROOT / "data"):
        raise ValueError("Use a new directory outside data/")
    destination = output / "modules"
    destination.mkdir(parents=True, exist_ok=False)
    prior = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for clip, recording, _ in recordings():
            print(clip, flush=True)
            profile_clip(clip, recording, destination)
    finally:
        cv2.setNumThreads(prior)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    (profile if args.profile else replay)(args.output.resolve())
