"""Persistent sampled human review and descriptive, explicitly sampled metrics."""

import csv
import copy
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

VISIBLE_LABELS = {"correct", "wrong", "missed"}


def localization_metrics(rows):
    def stats(values):
        values = np.asarray(values, dtype=float)
        return {"count": len(values), "mean_px": float(values.mean()) if len(values) else None,
                "rmse_px": float(np.sqrt(np.mean(values ** 2))) if len(values) else None,
                "median_px": float(np.median(values)) if len(values) else None,
                "p95_px": float(np.percentile(values, 95)) if len(values) else None,
                "max_px": float(values.max()) if len(values) else None}
    eligible = [r for r in rows if r['label'] in VISIBLE_LABELS]
    centered = [r for r in eligible if r['center_x_px'] is not None]
    paired = [r for r in centered if r['valid'] and r['original_valid']]
    return {"visible_labeled_points": len(eligible), "centered_points": len(centered),
            "pending_centers": len(eligible) - len(centered),
            "invalid_with_center": sum(not r['valid'] for r in centered),
            "current_valid": stats([r['error_px'] for r in centered if r['valid']]),
            "paired_both_valid": {"current": stats([r['error_px'] for r in paired]),
                                  "original_recorded": stats([r['original_error_px'] for r in paired])}}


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
                 phase_spec=None, predictions=None, sample_plan=None, require_centers=None):
        self.recording = Path(recording).resolve()
        self.predictions = Path(predictions).resolve() if predictions else None
        suffix = '_review_' + self.predictions.name if self.predictions else '_review'
        self.output = Path(output).resolve() if output else self.recording.with_name(self.recording.name + suffix)
        if self.output == self.recording or self.output.is_relative_to(self.recording):
            raise ValueError("核对输出必须位于原记录目录之外")
        checked = check_recording(self.recording)
        self.frames = read_rows(self.recording / "frames.csv")
        self.tracks = read_rows(self.recording / "displacements.csv")
        self.events = read_rows(self.recording / "events.csv")
        self.metadata = json.loads((self.recording / "metadata.json").read_text(encoding="utf-8"))
        self.n = checked["markers"]
        self.original_tracks = self.tracks
        fingerprint = hashlib.sha256()
        for name in ("metadata.json", "frames.csv", "displacements.csv", "events.csv", "reference_px.npy", "reference.npz"):
            fingerprint.update(name.encode())
            fingerprint.update((self.recording / name).read_bytes())
        original_identity = fingerprint.hexdigest()
        source_plan = None
        if sample_plan is not None:
            sample_plan = Path(sample_plan).resolve()
            if self.output == sample_plan.parent or self.output.is_relative_to(sample_plan.parent):
                raise ValueError("新标注不能写入原人工核对目录")
            source_state = json.loads(sample_plan.read_text(encoding='utf-8'))
            if source_state.get('fingerprint') != original_identity or source_state.get('version') != 1:
                raise ValueError('原抽样计划与录像校验不一致')
            source_plan = copy.deepcopy(source_state['plan'])
            if any(v is not None for v in (per_phase, seed, frames, start_seconds, phase_spec)):
                raise ValueError('复制原抽样计划时不能重新指定抽样参数')
        self.prediction_source = None
        if self.predictions:
            old_review = self.recording.with_name(self.recording.name + '_review')
            if (self.output == old_review or self.output.is_relative_to(old_review)
                    or self.output == self.predictions.parent or self.output.is_relative_to(self.predictions.parent)):
                raise ValueError('新标注必须与原标注、算法比较结果分开保存')
            comparison_path = self.predictions.parent / 'comparison.json'
            comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
            if (Path(comparison['recording']).resolve() != self.recording
                    or self.predictions.name not in comparison['methods']
                    or comparison['frames'] != len(self.frames) or comparison['markers'] != self.n):
                raise ValueError('派生算法结果与录像不匹配')
            for name, digest in comparison['source_sha256'].items():
                if hashlib.sha256((self.recording / name).read_bytes()).hexdigest() != digest:
                    raise ValueError('派生结果来源文件校验不一致')
            tracks_path = self.predictions / 'tracks.csv'
            derived = read_rows(tracks_path)
            if len(derived) != len(self.tracks):
                raise ValueError('派生轨迹行数错误')
            for k, row in enumerate(derived):
                i, j = divmod(k, self.n)
                if (int(row['record_index']) != i or int(row['marker_id']) != j
                        or row['valid'] not in ('0', '1')
                        or abs(float(row['elapsed_s']) - float(self.frames[i]['elapsed_s'])) > 1e-8
                        or not np.isfinite([float(row['elapsed_s']), float(row['x_px']), float(row['y_px'])]).all()):
                    raise ValueError('派生轨迹坐标、时间或编号不合法')
            self.tracks = derived
            self.prediction_source = {'method': self.predictions.name, 'directory': str(self.predictions),
                                     'tracks_sha256': hashlib.sha256(tracks_path.read_bytes()).hexdigest(),
                                     'comparison_sha256': hashlib.sha256(comparison_path.read_bytes()).hexdigest()}
            fingerprint.update(json.dumps(self.prediction_source, sort_keys=True).encode())
        identity = fingerprint.hexdigest()
        self.state_path = self.output / "annotations.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.state.get("version") != 1 or self.state.get("fingerprint") != identity:
                raise ValueError("核对记录版本或原始记录校验不一致，拒绝混用标注")
            plan = self.state["plan"]
            if source_plan is not None and source_plan != plan:
                raise ValueError('已有抽样计划与原核对计划不一致')
            if require_centers is not None and require_centers != self.state.get('require_centers', False):
                raise ValueError('已有核对的中心标注要求不可改变')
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
            if source_plan is not None:
                selected = source_plan['selected']
                names = source_plan['phase_by_frame']
                pools = {k: [] for k in source_plan['population_frames_by_phase']}
            elif phase_spec is not None:
                names, pools, selected, bins = visual_phase_plan(self.frames, phase_spec, seed)
            else:
                names, pools = make_phases(self.frames, self.events, start_seconds)
            if phase_spec is not None or source_plan is not None:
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
            if source_plan is not None:
                self.state['plan'] = source_plan
            self.state.update(prediction_source=self.prediction_source, centers={},
                              require_centers=bool(require_centers))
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
        self.state.setdefault('centers', {})
        for key, label in self.state["labels"].items():
            if key not in expected or label not in LABELS:
                raise ValueError("标注文件含未知帧、点或标签")
            i, j = map(int, key.split(":"))
            self.validate_label(i, j, label)
        for key, center in self.state['centers'].items():
            if key not in expected:
                raise ValueError('中心标注含未知点')
            self.validate_center(*map(int, key.split(':')), center)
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
        if label not in VISIBLE_LABELS:
            self.state['centers'].pop(key, None)
        self.save()

    def validate_center(self, frame, marker, center):
        self.validate_label(frame, marker, None)
        if center is None:
            return
        width, height = self.metadata['geometry']['output_size']
        if (not isinstance(center, list) or len(center) != 2
                or any(type(v) not in (int, float) for v in center)
                or not np.isfinite(center).all() or not 0 <= center[0] < width or not 0 <= center[1] < height):
            raise ValueError('中心必须是处理后图像范围内的有限像素坐标')
        if self.state['labels'].get(f'{frame}:{marker}') not in VISIBLE_LABELS:
            raise ValueError('请先将该点判断为正确、跟错或可见但漏跟踪，再标真实中心')

    def annotate_center(self, frame, marker, center):
        self.validate_center(frame, marker, center)
        key = f'{frame}:{marker}'
        if center is None:
            self.state['centers'].pop(key, None)
        else:
            self.state['centers'][key] = [float(v) for v in center]
        self.save()

    def rows(self):
        result = []
        for i in self.state["plan"]["selected"]:
            for j in range(self.n):
                row = self.tracks[i * self.n + j]
                original = self.original_tracks[i * self.n + j]
                center = self.state['centers'].get(f'{i}:{j}')
                dx = float(row['x_px']) - center[0] if center else None
                dy = float(row['y_px']) - center[1] if center else None
                valid = row['valid'] == '1'
                distance = float(np.hypot(dx, dy)) if center else None
                result.append({"record_index": i, "marker_id": j, "elapsed_s": self.frames[i]["elapsed_s"],
                               "phase": self.state["plan"]["phase_by_frame"][i], "valid": row["valid"] == "1",
                               "x_px": row["x_px"], "y_px": row["y_px"],
                               "label": self.state["labels"].get(f"{i}:{j}"),
                               'center_x_px': center[0] if center else None, 'center_y_px': center[1] if center else None,
                               'error_dx_px': dx if valid else None, 'error_dy_px': dy if valid else None,
                               'error_px': distance if valid else None,
                               'invalid_held_distance_px': distance if not valid else None,
                               'original_valid': original['valid'] == '1',
                               'original_error_px': float(np.hypot(float(original['x_px']) - center[0],
                                                                  float(original['y_px']) - center[1]))
                               if center and original['valid'] == '1' else None})
        return result

    def report(self):
        rows = self.rows()
        phases = {phase: metrics([r for r in rows if r["phase"] == phase])
                  for phase in self.state["plan"]["population_frames_by_phase"]}
        complete = all(row["label"] is not None for row in rows)
        localization = localization_metrics(rows)
        centers_complete = complete and localization['pending_centers'] == 0
        baseline = phases.get("干扰前", {}).get("correct_tracking_rate")
        changes = {}
        if complete and baseline is not None:
            changes = {phase: 100 * (baseline - values["correct_tracking_rate"])
                       for phase, values in phases.items()
                       if phase.startswith("干扰") and phase != "干扰前" and values["correct_tracking_rate"] is not None}
        return {"status": "complete" if complete else "in_progress", "recording": str(self.recording),
                'prediction_source': self.prediction_source,
                'center_status': 'complete' if centers_complete else 'in_progress',
                'review_complete': complete and (centers_complete or not self.state.get('require_centers', False)),
                'localization': {'sample_overall': localization,
                                 'by_phase': {p: localization_metrics([r for r in rows if r['phase'] == p]) for p in phases},
                                 'by_marker': {str(j): localization_metrics([r for r in rows if r['marker_id'] == j]) for j in range(self.n)}},
                "sampling": self.state["plan"], "sample_overall": metrics(rows), "by_phase": phases,
                "by_marker": {str(j): metrics([r for r in rows if r["marker_id"] == j]) for j in range(self.n)},
                "correct_rate_drop_from_baseline_percentage_points": changes,
                "limitations": ["这是抽样中的人工分类结果，不是全录像准确率；各阶段抽样数量不同，不直接外推总体。",
                                "可判断的可见点作为正确/跟错/漏跟踪的分母；不可见、待确认、未标注均单列。",
                                "待确认属于已核对但未判定，不可见时宣称有效也不直接等同于位置错误。",
                                "进行中的统计是暂存结果；手选失败帧用于诊断，不能估计全段失败率。",
                                "定位误差为有效输出到人工中心的欧氏距离（处理后图像像素）；正确和跟错均纳入，漏跟保持位置不纳入。",
                                "只标部分中心时定位统计仅代表已标中心子集；应标所有可见抽样点以减少选择偏差。",
                                "原/新定位比较限双方都有效且有人工中心的同一批点；不可见和待确认不计算定位误差。抽帧不能确定连续正确恢复时间。",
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
        lines.append('核对对象：' + (self.prediction_source['method'] if self.prediction_source else '原录制输出'))
        lines.append('分类和中心核对整体完成：' + ('是' if report['review_complete'] else '否'))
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
        for phase, values in [('抽样整体', report['localization']['sample_overall']), *report['localization']['by_phase'].items()]:
            loc = values['current_valid']
            lines.append(f"{phase}：中心已标 {values['centered_points']}，可见已分类点待补中心 {values['pending_centers']}；有效定位样本 {loc['count']}。")
            if loc['count']:
                lines.append(f"  定位误差均值 {loc['mean_px']:.3f} px，RMSE {loc['rmse_px']:.3f} px，P95 {loc['p95_px']:.3f} px，最大 {loc['max_px']:.3f} px。")
            paired = values['paired_both_valid']
            if self.predictions and paired['current']['count']:
                lines.append(f"  双方有效的同一批 {paired['current']['count']} 点：原录制均值 {paired['original_recorded']['mean_px']:.3f} px，当前均值 {paired['current']['mean_px']:.3f} px。")
        lines.extend(report["limitations"])
        self.atomic_text("report.txt", "\n".join(lines) + "\n")

    def atomic_text(self, name, text):
        path = self.output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
