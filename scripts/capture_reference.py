"""Interactive unloaded reference capture for one OpenCV sensor camera."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from utils.proc_utils import keypoints_to_array, marker_lexsort
from utils.sensor_io import FramePreprocessor, SensorCamera, SensorConfig, make_detector
from utils.sensor_reference import ReferenceCollector, save_reference
from utils.sensor_ui import ensure_gui, preview_frame


def main():
    parser = argparse.ArgumentParser(description="采集单传感器的无接触 marker 参考点")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "cfg/sensor/standalone.yaml"))
    parser.add_argument("--overwrite", action="store_true", help="允许替换该配置已有的参考点")
    parser.add_argument("--check-config", action="store_true", help="只检查配置和标定，不打开相机")
    args = parser.parse_args()
    config = SensorConfig(args.config)
    preprocess = FramePreprocessor(config)
    detect = make_detector(config, preprocess)
    print(f"配置有效；跟踪图像 {preprocess.output_size}；预期 {config.num_kpts} 个 marker")
    if args.check_config:
        return
    if config.reference_path.exists() and not args.overwrite:
        raise FileExistsError(f"参考点已存在：{config.reference_path}；重新采集时请加 --overwrite")
    ensure_gui()
    print("请保持硅胶无接触、照明稳定，检查每个 marker 恰好有一个检测点。")
    print("空格：开始/重新采集；S：采集完成并检查编号后保存；Q/Esc：退出不保存。")
    if args.overwrite:
        print(f"保存时会替换：{config.reference_path}")
    collector = None
    reference = jitter = frozen_frame = frozen_threshold = None
    status = "Check detections; SPACE to collect an unloaded reference"
    window = "Reference capture: markers | detector"
    try:
        with SensorCamera(config) as camera:
            while True:
                # Freeze the accepted reference for an explicit visual check before saving.
                if reference is None:
                    raw = camera.read()
                    if raw is None:
                        raise OSError("视频已结束，参考点尚未保存")
                    frame = preprocess(raw)
                    detection = detect(frame)
                    threshold = detection["thres"]
                    points = keypoints_to_array(detection["blobs"])
                    points = marker_lexsort(points, config.data["tracking"]["sort_tolerance"])
                    if collector is not None:
                        collector.add(points)
                        status = (
                            f"Collecting {len(collector.samples)}/{collector.options['sample_frames']}: "
                            f"{collector.reason}"
                        )
                        if collector.ready:
                            try:
                                reference, jitter = collector.finish()
                            except ValueError as error:
                                print(error)
                                status = "Unstable capture. Keep unloaded; SPACE to retry"
                                collector = None
                            else:
                                frozen_frame, frozen_threshold = frame.copy(), threshold.copy()
                                status = "READY: check IDs, S to save; SPACE to recapture"
                                if config.data["reference"]["sample_frames"] == 1:
                                    print("单帧采集完成；未进行跨帧抖动评估。请检查编号，按 S 保存。")
                                else:
                                    print(f"采集完成，最大偏差 {jitter.max():.2f}px。请检查编号，按 S 保存。")
                        elif collector.exhausted:
                            print(f"采集超时：{collector.reason}。检查数量、阈值和照明，按空格重试。")
                            status = "Capture timed out. Check detections; SPACE to retry"
                            collector = None
                if reference is not None:
                    frame, threshold, points = frozen_frame, frozen_threshold, reference
                view = preview_frame(
                    frame,
                    threshold,
                    points,
                    config,
                    [
                        f"Detected {len(points)}/{config.num_kpts} | reference pixels: x right, y down",
                        status,
                        "SPACE collect/retry | S save | Q quit (unsaved)",
                    ],
                )
                cv2.imshow(window, view)
                key = cv2.waitKey(20 if reference is not None else 1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    print("已退出，未保存新的参考点。")
                    return
                if key == ord(" "):
                    collector = ReferenceCollector(config)
                    reference = None
                elif key in (ord("s"), ord("S")):
                    if reference is None:
                        print("请先按空格完成稳定的参考点采集。")
                    else:
                        path = save_reference(
                            config, preprocess, reference, jitter, frozen_frame, overwrite=args.overwrite
                        )
                        print(f"已保存 {len(reference)} 个参考点：{path}\n编号预览：{path.with_suffix('.png')}")
                        return
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已取消采集。", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, cv2.error) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
