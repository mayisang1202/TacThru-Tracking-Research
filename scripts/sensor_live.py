"""Live marker tracking, pixel displacement visualization and CSV recording."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from utils.proc_utils import KeypointsKFProcessor
from utils.sensor_adaptive_detection import make_tracking_detector
from utils.sensor_io import FramePreprocessor, SensorCamera, SensorConfig
from utils.sensor_reference import load_reference
from utils.sensor_recording import ExperimentRecorder
from utils.sensor_ui import ensure_gui, preview_frame


def main():
    parser = argparse.ArgumentParser(description="单传感器实时 marker 跟踪及像素位移")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "cfg/sensor/standalone.yaml"))
    parser.add_argument("--detector", choices=("baseline", "adaptive"), default="baseline",
                        help="baseline 使用配置中的固定阈值（默认），adaptive 使用高斯自适应阈值 31×31、C=5")
    parser.add_argument("--record", action="store_true", help="启动后立即保存原始 PNG、追踪 CSV 和实验快照")
    parser.add_argument("--headless", action="store_true", help="不打开图形窗口；可配合 --record 使用")
    parser.add_argument("--max-frames", type=int, help="处理指定帧数后退出")
    parser.add_argument("--check-config", action="store_true", help="只检查配置和标定，不打开相机")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames 必须大于 0")
    config = SensorConfig(args.config)
    preprocess = FramePreprocessor(config)
    detector_spec = {"name": args.detector}
    label = args.detector
    if args.detector == "adaptive":
        detector_spec.update(block_size=31, c=5.0)
        label = f"adaptive {detector_spec['block_size']}x{detector_spec['block_size']} C={detector_spec['c']:g}"
    detector = make_tracking_detector(config, preprocess, detector_spec)
    print(f"配置有效；检测器 {label}；跟踪图像 {preprocess.output_size}；预期 {config.num_kpts} 个 marker")
    if args.check_config:
        return
    reference, reference_metadata = load_reference(config, preprocess)
    # Preserve the saved IDs. Sorting again after subpixel averaging could change row bins.
    tracker = KeypointsKFProcessor(reference, detector, sort_tolerance=None, **config.tracker_kwargs())
    if not args.headless:
        ensure_gui()
    print("绿色：有效跟踪；红色：当前未匹配，位置保持上次估计；黄色箭头：相对参考点的位移。")
    print("R：开始/停止完整记录；1/2：标记干扰开始/结束；Q/Esc：退出。位移单位为处理后图像的像素。")
    recorder = None
    record_requested = args.record
    window = f"Sensor live: markers | {label}"
    frame_index = 0
    fps = 0.0
    previous = None
    last_report = 0.0
    try:
        with SensorCamera(config) as camera:
            while args.max_frames is None or frame_index < args.max_frames:
                if record_requested and recorder is None:
                    # Snapshot BEFORE processing the first saved frame, including mid-run R starts.
                    recorder = ExperimentRecorder(config, preprocess, reference, reference_metadata, tracker,
                                                  detector_spec=detector_spec)
                    print(f"开始记录：{recorder.path}")
                raw = camera.read()
                if raw is None:
                    if not frame_index:
                        raise OSError("视频中没有可读取的帧")
                    print("视频已结束。")
                    break
                timestamp_ns, monotonic_ns = time.time_ns(), time.monotonic_ns()
                processing_start = time.perf_counter_ns()
                frame = preprocess(raw)
                preprocess_end = time.perf_counter_ns()
                result = tracker(frame)
                tracking_end = time.perf_counter_ns()
                now = time.monotonic()
                if previous is not None:
                    current_fps = 1 / max(now - previous, 1e-9)
                    fps = current_fps if fps == 0 else 0.9 * fps + 0.1 * current_fps
                previous = now
                if recorder is not None:
                    recorder.write(
                        frame_index, timestamp_ns, monotonic_ns, raw, result,
                        preprocess_ms=(preprocess_end - processing_start) / 1e6,
                        tracking_ms=(tracking_end - preprocess_end) / 1e6,
                    )
                n_valid = int(result["valid"].sum())
                state = "OK" if n_valid == len(reference) else "LOST" if n_valid == 0 else "PARTIAL"
                valid_delta = result["displacement"][result["valid"]]
                mean = f"{np.linalg.norm(valid_delta, axis=1).mean():.2f}" if n_valid else "n/a"
                status = f"{state}: valid {n_valid}/{len(reference)} | {fps:.1f} FPS | mean displacement {mean} px"
                if args.headless:
                    if now - last_report >= 1:
                        print(status)
                        last_report = now
                else:
                    view = preview_frame(
                        frame,
                        result["thres"],
                        result["marker"],
                        config,
                        [
                            status,
                            f"{label} | Detected {len(result['all_kpts'])} | Recording: {'ON' if recorder else 'OFF'}",
                            "R record/stop | 1/2 interference start/end | Q quit",
                        ],
                        reference=reference,
                        valid=result["valid"],
                    )
                    cv2.imshow(window, view)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        frame_index += 1
                        break
                    if key in (ord("r"), ord("R")):
                        record_requested = not record_requested
                        if not record_requested and recorder is not None:
                            recorder.close()
                            print(f"记录已保存：{recorder.path}")
                            recorder = None
                    if key in (ord("1"), ord("2")) and recorder is not None:
                        label = "interference_start" if key == ord("1") else "interference_end"
                        recorder.mark_event(label)
                        print(f"事件已记录：{label}，显示帧 {frame_index}")
                frame_index += 1
    finally:
        if recorder is not None:
            recorder.close(complete=sys.exc_info()[0] is None)
            print(f"记录已保存：{recorder.path}")
        if not args.headless:
            cv2.destroyAllWindows()
    print(f"结束，共处理 {frame_index} 帧。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止。", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, cv2.error) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
