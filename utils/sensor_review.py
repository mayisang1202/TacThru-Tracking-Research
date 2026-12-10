"""Persistent sampled human review and descriptive, explicitly sampled metrics."""

import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np

from scripts.check_recording import check_recording, read_rows
from utils.sensor_evaluation import recovery_metrics
from utils.sensor_recording import write_json


LABELS = {"correct": "正确", "wrong": "跟错/明显偏位", "missed": "可见但漏跟踪",
          "invisible": "不可见", "unsure": "待确认"}


def make_phases(frames, events, start_seconds=0):
    times = np.array([int(f["monotonic_ns"]) for f in frames], dtype=np.int64)
    # Reuse validation for paired, ordered events. An unfinished final interference is allowed.
    recovery_metrics(events, np.ones((len(frames), 1), bool), times, 1)
    boundaries = []
    number = 0
    for event in events:
        if event["label"] == "interference_start":
            number += 1
            boundaries.append((int(event["event_monotonic_ns"]), f"干扰{number}"))
        elif event["label"] == "interference_end":
            boundaries.append((int(event["event_monotonic_ns"]), f"干扰{number}结束后"))
    phase_names = []
    for time in times:
        phase = "干扰前" if boundaries else "全段（无事件）"
        for boundary, name in boundaries:
            if time >= boundary:
                phase = name
        phase_names.append(phase)
    pools = {}
    for i, phase in enumerate(phase_names):
        if (int(times[i]) - int(times[0])) / 1e9 >= start_seconds:
            pools.setdefault(phase, []).append(i)
    return phase_names, pools


def visual_phase_plan(frames, spec, seed):
    """Use independently inspected frame boundaries, then sample each time stratum."""
    start, end = spec.get("start_index"), spec.get("end_index")
    if (spec.get("version") != 1 or type(start) is not int or type(end) is not int
            or not 0 < start < end < len(frames)):
        raise ValueError("图像边界必须满足 0 < 开始帧 < 结束帧 < 总帧数")
    counts = spec.get("phase_counts", [5, 20, 5])
    if (not isinstance(counts, list) or len(counts) != 3
            or any(type(n) is not int or n < 1 for n in counts)):
        raise ValueError("三个阶段的抽样数量必须为正整数")
    if not spec.get("definition"):
        raise ValueError("图像边界必须说明判定口径")
    times = [int(f["monotonic_ns"]) for f in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("时间分层抽样需要严格递增的帧时间")
    names, pools, selected, bins = [], {}, [], []
    rng = random.Random(seed)
    for label, left, right, count in zip(
            ["干扰前", "干扰1", "干扰1结束后"], [0, start, end],
            [start, end, len(frames)], counts):
        pool = list(range(left, right))
        names.extend([label] * len(pool))
        pools[label] = pool
        lo = times[left]
        hi = times[right] if right < len(times) else times[-1] + 1
        for j in range(count):
            a = lo + (hi - lo) * j // count
            b = lo + (hi - lo) * (j + 1) // count
            candidates = [i for i in pool if a <= times[i] < b]
            if not candidates:
                raise ValueError(f"{label}第 {j + 1} 个时间小段无帧，无法按要求抽样")
            index = rng.choice(candidates)
            selected.append(index)
            bins.append({"phase": label, "bin": j + 1, "record_index": index,
                         "start_s": (a - times[0]) / 1e9, "end_s": (b - times[0]) / 1e9})
    return names, pools, sorted(selected), bins


def metrics(items):
    counts = {label: sum(row["label"] == label for row in items) for label in LABELS}
    pending = sum(row["label"] is None for row in items)
    eligible = counts["correct"] + counts["wrong"] + counts["missed"]
    emitted = counts["correct"] + counts["wrong"]
    invisible_valid = sum(row["label"] == "invisible" and row["valid"] for row in items)
    ratio = lambda a, b: a / b if b else None
    return {"sampled_point_frames": len(items), "pending": pending, "counts": counts,
            "eligible_visible_point_frames": eligible,
            "correct_tracking_rate": ratio(counts["correct"], eligible),
            "wrong_tracking_rate": ratio(counts["wrong"], eligible),
            "missed_tracking_rate": ratio(counts["missed"], eligible),
            "correct_among_judged_visible_valid_outputs": ratio(counts["correct"], emitted),
            "invisible_but_program_valid": invisible_valid,
            "invisible_but_program_valid_rate": ratio(invisible_valid, counts["invisible"]),
            "excluded_or_pending_rate": ratio(counts["invisible"] + counts["unsure"] + pending, len(items))}


class ReviewSession:
    def __init__(self, recording, output=None, *, per_phase=None, seed=None, frames=None, start_seconds=None,
                 phase_spec=None):
        self.recording = Path(recording).resolve()
        self.output = Path(output).resolve() if output else self.recording.with_name(self.recording.name + "_review")
        if self.output == self.recording or self.output.is_relative_to(self.recording):
            raise ValueError("核对输出必须位于原记录目录之外")
        checked = check_recording(self.recording)
        self.frames = read_rows(self.recording / "frames.csv")
        self.tracks = read_rows(self.recording / "displacements.csv")
        self.events = read_rows(self.recording / "events.csv")
        self.metadata = json.loads((self.recording / "metadata.json").read_text(encoding="utf-8"))
        self.n = checked["markers"]
        fingerprint = hashlib.sha256()
        for name in ("metadata.json", "frames.csv", "displacements.csv", "events.csv", "reference_px.npy", "reference.npz"):
            fingerprint.update(name.encode())
            fingerprint.update((self.recording / name).read_bytes())
        identity = fingerprint.hexdigest()
        self.state_path = self.output / "annotations.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.state.get("version") != 1 or self.state.get("fingerprint") != identity:
                raise ValueError("核对记录版本或原始记录校验不一致，拒绝混用标注")
            plan = self.state["plan"]
            if phase_spec is not None and phase_spec != plan.get("visual_phase_spec"):
                raise ValueError("已有图像边界计划不可改变；请使用新的核对目录")
            for key, value in (("per_phase", per_phase), ("seed", seed), ("manual_frames", frames), ("start_seconds", start_seconds)):
                if value is not None and value != plan[key]:
                    raise ValueError("已有抽帧计划不可改变；请省略抽帧参数以继续，或指定新的 --output 目录")
        else:
            if phase_spec is not None and (per_phase is not None or frames is not None
                                           or start_seconds not in (None, 0)):
                raise ValueError("图像边界计划不能与手选帧、每阶段固定数量或跳过开头同时使用")
            per_phase = 10 if per_phase is None else per_phase
            seed = 42 if seed is None else seed
            start_seconds = 0.0 if start_seconds is None else start_seconds
            if per_phase < 1 or not np.isfinite(start_seconds) or start_seconds < 0:
                raise ValueError("每阶段帧数必须大于零，起始秒数必须非负且有限")
            if phase_spec is not None:
                names, pools, selected, bins = visual_phase_plan(self.frames, phase_spec, seed)
            else:
                names, pools = make_phases(self.frames, self.events, start_seconds)
            if phase_spec is not None:
                pass
            elif frames is None:
                rng = random.Random(seed)
                selected = sorted(i for pool in pools.values() for i in rng.sample(pool, min(per_phase, len(pool))))
            else:
                if len(set(frames)) != len(frames) or any(i < 0 or i >= len(self.frames) for i in frames):
                    raise ValueError("手选帧号须不重复且位于记录范围内（从零开始）")
                selected = sorted(frames)
                if any(i not in {j for pool in pools.values() for j in pool} for i in selected):
                    raise ValueError("手选帧不能早于 --start-seconds")
            if not selected:
                raise ValueError("没有可核对帧，请检查抽帧范围")
            self.output.mkdir(parents=True, exist_ok=True)
            if any(p.name != '.lock' for p in self.output.iterdir()):
                raise ValueError("输出目录非空且没有可继续的 annotations.json，请选择新目录")
            self.state = {"version": 1, "recording": str(self.recording), "fingerprint": identity,
                          "plan": {"per_phase": per_phase, "seed": seed, "start_seconds": start_seconds,
                                   "manual_frames": frames, "method": "manual" if frames is not None else "stratified_random",
                                   "selected": selected, "phase_by_frame": names,
                                   "population_frames_by_phase": {k: len(v) for k, v in pools.items()}},
                          "labels": {}}
            if phase_spec is not None:
                self.state["plan"].update({"visual_phase_spec": phase_spec,
                                           "method": "visual_boundary_time_stratified_random",
                                           "per_phase": None, "time_bins": bins})
        spec = self.state["plan"].get("visual_phase_spec")
        if spec is not None:
            if (spec.get("recording") != self.recording.name
                    or spec.get("frames_csv_sha256") != hashlib.sha256(
                        (self.recording / "frames.csv").read_bytes()).hexdigest()):
                raise ValueError("图像边界与原始录像不匹配")
            names, pools, selected, bins = visual_phase_plan(self.frames, spec, self.state["plan"]["seed"])
            plan = self.state["plan"]
            if (plan["phase_by_frame"] != names or plan["selected"] != selected
                    or plan["population_frames_by_phase"] != {k: len(v) for k, v in pools.items()}
                    or plan["time_bins"] != bins):
                raise ValueError("已保存的抽帧计划与图像边界不一致")
        expected = {f"{i}:{j}" for i in self.state["plan"]["selected"] for j in range(self.n)}
        for key, label in self.state["labels"].items():
            if key not in expected or label not in LABELS:
                raise ValueError("标注文件含未知帧、点或标签")
            i, j = map(int, key.split(":"))
            self.validate_label(i, j, label)
        self.save()

    def validate_label(self, frame, marker, label):
        if frame not in self.state["plan"]["selected"] or not 0 <= marker < self.n:
            raise ValueError("只能标注抽帧计划中的点；上下文回看帧不计入统计")
        if label is not None and label not in LABELS:
            raise ValueError("未知标签")
        valid = self.tracks[frame * self.n + marker]["valid"] == "1"
        if (label in ("correct", "wrong") and not valid) or (label == "missed" and valid):
            raise ValueError("valid=0 的可见点请选择漏跟踪；valid=1 的可见点请选择正确或跟错")

    def annotate(self, frame, marker, label):
        self.validate_label(frame, marker, label)
        key = f"{frame}:{marker}"
        if label is None:
            self.state["labels"].pop(key, None)
        else:
            self.state["labels"][key] = label
        self.save()

    def rows(self):
        result = []
        for i in self.state["plan"]["selected"]:
            for j in range(self.n):
                row = self.tracks[i * self.n + j]
                result.append({"record_index": i, "marker_id": j, "elapsed_s": self.frames[i]["elapsed_s"],
                               "phase": self.state["plan"]["phase_by_frame"][i], "valid": row["valid"] == "1",
                               "x_px": row["x_px"], "y_px": row["y_px"],
                               "label": self.state["labels"].get(f"{i}:{j}")})
        return result

    def report(self):
        rows = self.rows()
        phases = {phase: metrics([r for r in rows if r["phase"] == phase])
                  for phase in self.state["plan"]["population_frames_by_phase"]}
        complete = all(row["label"] is not None for row in rows)
        baseline = phases.get("干扰前", {}).get("correct_tracking_rate")
        changes = {}
        if complete and baseline is not None:
            changes = {phase: 100 * (baseline - values["correct_tracking_rate"])
                       for phase, values in phases.items()
                       if phase.startswith("干扰") and phase != "干扰前" and values["correct_tracking_rate"] is not None}
        return {"status": "complete" if complete else "in_progress", "recording": str(self.recording),
                "sampling": self.state["plan"], "sample_overall": metrics(rows), "by_phase": phases,
                "by_marker": {str(j): metrics([r for r in rows if r["marker_id"] == j]) for j in range(self.n)},
                "correct_rate_drop_from_baseline_percentage_points": changes,
                "limitations": ["这是抽样中的人工分类结果，不是全录像准确率；各阶段抽样数量不同，不直接外推总体。",
                                "可判断的可见点作为正确/跟错/漏跟踪的分母；不可见、待确认、未标注均单列。",
                                "待确认属于已核对但未判定，不可见时宣称有效也不直接等同于位置错误。",
                                "进行中的统计是暂存结果；手选失败帧用于诊断，不能估计全段失败率。",
                                "当前不标精确中心，不计算定位像素误差；抽帧不能确定连续正确恢复时间。",
                                ("阶段采用图像判读边界，存在渐变和判读不确定性；不是接触力传感器测得的时刻。"
                                 if self.state["plan"].get("visual_phase_spec") else
                                 "阶段边界使用主机按键时间；正确率差异是描述性结果，不证明干扰因果效应。")]}

    def save(self):
        write_json(self.state_path, self.state)
        report = self.report()
        write_json(self.output / "report.json", report)
        text = io.StringIO(newline="")
        rows = self.rows()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        self.atomic_text("annotations.csv", text.getvalue())
        def percent(value):
            return "不可计算" if value is None else f"{value:.2%}"
        lines = ["人工追踪核对报告", f"状态：{'已完成' if report['status'] == 'complete' else '未完成（暂存统计）'}",
                 f"抽取 {len(self.state['plan']['selected'])} 帧；待标注 {report['sample_overall']['pending']} 个点帧"]
        spec = self.state["plan"].get("visual_phase_spec")
        if spec:
            lines.append(f"图像边界（record_index，从 0 起）：开始 {spec['start_index']}，"
                         f"结束 {spec['end_index']}；干扰区间左闭右开。")
            lines.append("判定口径：" + spec["definition"])
        for phase, values in report["by_phase"].items():
            lines.append(f"{phase}：可判断可见点 {values['eligible_visible_point_frames']}；正确 {percent(values['correct_tracking_rate'])}；"
                         f"跟错 {percent(values['wrong_tracking_rate'])}；漏跟踪 {percent(values['missed_tracking_rate'])}；"
                         f"不可见 {values['counts']['invisible']}；待确认 {values['counts']['unsure']}；未标 {values['pending']}")
        for phase, drop in report["correct_rate_drop_from_baseline_percentage_points"].items():
            lines.append(f"{phase} 相对干扰前正确率下降：{drop:.2f} 个百分点（负数表示上升）")
        lines.extend(report["limitations"])
        self.atomic_text("report.txt", "\n".join(lines) + "\n")

    def atomic_text(self, name, text):
        path = self.output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
