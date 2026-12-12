"""Evaluate observable tracking statistics from a complete PNG recording, without a camera."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from scripts.check_recording import check_recording, read_rows
from utils.sensor_evaluation import evaluate_tables


def evaluate_recording(directory, *, stationary=(), stable_frames=5, replay=False):
    directory = Path(directory).resolve()
    checked = check_recording(directory, replay=replay)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    report = evaluate_tables(read_rows(directory / "frames.csv"), read_rows(directory / "displacements.csv"),
                             read_rows(directory / "events.csv"), checked["markers"], metadata["configured_fps"],
                             stationary=stationary, stable_frames=stable_frames)
    return {"evaluation_version": 1, "recording": str(directory), "integrity_passed": True,
            "detector": checked["detector"], "replay_matches": checked["replay_matches"],
            "definitions": {
                "validity": "按帧/点等权统计程序 valid 标志，不是真实准确率，也不判断编号交换。",
                "loss": "连续 valid=0 为一次丢失；时间从首个无效帧到首个恢复帧。末尾未恢复仅报告截至末帧的下界，不补帧间隔；开头丢失可能早于记录。",
                "recovery": "结束按键之后、下一次开始按键之前，首次连续 N 帧有效；报告该段起点和确认时刻相对结束按键的延迟。不证明物理 marker 正确恢复；not_observed 表示观察窗口内未确认。",
                "stationary": "仅分析用户指定的静止区间 [start,end)，时间相对首个记录帧；有效点围绕自身均值的二维 RMS，含漂移。相邻位移仅用连续两帧都有效的样本，不跨丢失间隙。非定位误差。",
                "performance": "使用采集时保存的耗时，不是本次评估耗时。读帧率不是曝光帧率；写入耗时不含最后 frames.csv 提交；不能单凭这些值确定硬件丢帧或录制带来的降速。",
                "candidates": "候选数量多/少只表示与参考点数量的差异，不能推断误检率或漏检率。",
            }, **report}


def summary(report):
    perf = report["performance"]
    fps = perf["host_read_fps"]
    lines = ["追踪自动评估（程序有效性，不是真实准确率）",
             f"帧数：{report['frames']}；marker：{report['markers']}；观察跨度：{report['observed_span_s']:.3f} s",
             f"点帧有效率：{report['program_valid_rate']:.2%}；全部点有效的帧比例：{report['all_markers_valid_frame_rate']:.2%}",
             f"至少一个点无效的最长连续段：{report['any_marker_invalid']['longest_invalid_run_frames']} 帧",
             f"主机读取帧率：{f'{fps:.2f}' if fps is not None else '不可计算'} FPS",
             f"处理耗时均值/P95：{perf['timing_ms']['processing_ms']['mean']:.3f}/{perf['timing_ms']['processing_ms']['p95']:.3f} ms",
             f"写入耗时均值/P95：{perf['timing_ms']['write_ms']['mean']:.3f}/{perf['timing_ms']['write_ms']['p95']:.3f} ms"]
    for index, event in enumerate(report["recovery"], 1):
        result = event["all_markers"]
        detail = (f"稳定有效段起点延迟 {result['onset_latency_s']:.3f} s，确认延迟 {result['confirmation_latency_s']:.3f} s"
                  if result["status"] == "observed" else "观察窗口内未确认全部点稳定有效（可能观察时间不足）")
        lines.append(f"干扰 {index}：{detail}；连续 {report['recovery_stable_frames']} 帧标准")
    for window in report["stationary"]:
        values = [m["position_rms_about_mean_px"] for m in window["per_marker"] if m["position_rms_about_mean_px"] is not None]
        detail = f"可计算点的 RMS 均值 {sum(values)/len(values):.4f} px" if values else "有效样本不足"
        lines.append(f"静止区间 [{window['start_s']}, {window['end_s']}) s：{detail}；逐点覆盖率见 JSON")
    lines.extend(f"提示：{w}" for w in report["warnings"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="离线评估程序有效性、连续丢失、恢复、静止抖动与耗时；不计算真实准确率")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--stationary", nargs=2, type=float, action="append", default=[], metavar=("START", "END"),
                        help="人工确认的静止区间，单位秒，相对记录开始；可重复指定")
    parser.add_argument("--stable-frames", type=int, default=5, help="恢复确认所需连续有效帧数，默认 5")
    parser.add_argument("--replay", action="store_true", help="同时核对当前代码的离线重放结果")
    parser.add_argument("--output", type=Path, help="保存完整 JSON 到记录目录之外的新文件；不覆盖已有文件")
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.recording.resolve()):
        parser.error("评估输出必须位于原记录目录之外")
    report = evaluate_recording(args.recording, stationary=args.stationary, stable_frames=args.stable_frames, replay=args.replay)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(summary(report))
    if args.output:
        print(f"完整报告：{args.output.resolve()}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, cv2.error) as error:
        print(f"评估失败：{error}", file=sys.stderr)
        sys.exit(1)
