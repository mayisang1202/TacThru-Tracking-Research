"""Archive paired development/holdout metrics and completed reviews, read-only sources."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_recording import read_rows
from scripts.summarize_tracking_experiments import aggregate, write_csv, write_json
from utils.experiment_metrics import recorded_window, recovery_after_boundary
from utils.sensor_review import ReviewSession, metrics, localization_metrics

ROOT = Path(__file__).resolve().parents[1]
IDS = ('DS01-1', 'DS01-2', 'P01-1', 'P01-2')
HOLDOUT_IDS = ('DS01-3', 'DS01-4', 'DS01-5', 'P01-3', 'P01-4', 'P01-5')
PHASES = {'before': '干扰前', 'intervention': '干扰1', 'after': '干扰1结束后'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_labels(original, adaptive):
    def index(rows):
        result = {(r['record_index'], r['marker_id']): r for r in rows}
        if len(result) != len(rows):
            raise ValueError('Duplicate point-frame in review')
        return result
    old, new = index(original), index(adaptive)
    if old.keys() != new.keys():
        raise ValueError('Original and adaptive reviews must use identical point-frames')
    counts = Counter()
    for key, row in old.items():
        if row['phase'] != new[key]['phase']:
            raise ValueError('Phase mismatch')
        counts[f"{row['label']} -> {new[key]['label']}"] += 1
    return dict(sorted(counts.items()))


def paired_center_difference(localization):
    paired = localization['paired_both_valid']
    current, original = paired['current']['mean_px'], paired['original_recorded']['mean_px']
    return current - original if current is not None and original is not None else None


def flatten(name, method, scope, auto, human, timing, *, split='development'):
    row = dict(id=name, group=name.split('-')[0], split=split, method=method, scope=scope,
               frames=auto['frames'], point_frames=auto['point_frames'],
               invalid_point_frames=auto['invalid_point_frames'],
               program_valid_rate=auto['program_valid_rate'],
               all_markers_valid_frame_rate=auto['all_markers_valid_frame_rate'],
               no_markers_valid_frame_rate=auto['no_markers_valid_frame_rate'],
               any_marker_loss_episode_count=auto['any_marker_invalid']['loss_episode_count'],
               any_marker_longest_loss_s=auto['any_marker_invalid']['longest_observed_loss_s'],
               max_single_marker_loss_s=max(m['longest_observed_loss_s'] for m in auto['per_marker']),
               candidate_mean=auto['candidates']['count']['mean'],
               candidate_p95=auto['candidates']['count']['p95'],
               candidate_above_reference_rate=auto['candidates']['above_reference_count_frame_rate'],
               valid_displacement_mean_px=auto['valid_displacement_from_reference_px']['mean'],
               human_sample_count=human['sampled_point_frames'], human_eligible=human['eligible_visible_point_frames'],
               human_correct_rate=human['correct_tracking_rate'], human_missed_rate=human['missed_tracking_rate'],
               human_wrong_rate=human['wrong_tracking_rate'],
               human_correct_among_valid=human['correct_among_judged_visible_valid_outputs'],
               human_excluded_or_pending_rate=human['excluded_or_pending_rate'])
    row.update({f'human_{k}_count': v for k, v in human['counts'].items()})
    row.update(human_pending=human['pending'])
    for key in ('offline_tracking_ms', 'offline_preprocess_ms', 'offline_processing_ms'):
        for stat in ('mean', 'p50', 'p95', 'max'):
            row[f'whole_clip_{key}_{stat}'] = timing[key][stat]
    return row


def summarize(output, comparison_root, *, split='development'):
    if split not in ('development', 'holdout'):
        raise ValueError('split must be development or holdout')
    ids = IDS if split == 'development' else HOLDOUT_IDS
    output, comparison_root = Path(output).resolve(), Path(comparison_root).resolve()
    if output.exists() or output.is_relative_to(comparison_root) or output.is_relative_to(ROOT / 'data'):
        raise ValueError('Choose a new output outside source data/comparison directories')
    manifest = json.loads((comparison_root / 'artifact_sha256.json').read_text())
    for path, expected in manifest.items():
        if digest(comparison_root / path) != expected:
            raise ValueError(f'Comparison artifact changed: {path}')
    freeze = json.loads((comparison_root / 'freeze.json').read_text()) if split == 'holdout' else None
    output.mkdir(parents=True)
    rows, markers, recovery_rows, center_rows, transitions, flags, sources = [], [], [], [], [], [], {}
    sources[str(comparison_root / 'artifact_sha256.json')] = digest(comparison_root / 'artifact_sha256.json')
    if freeze is not None:
        sources[str(comparison_root / 'freeze.json')] = digest(comparison_root / 'freeze.json')
    for name in ids:
        cmp_path = comparison_root / name / 'comparison.json'
        comparison = json.loads(cmp_path.read_text())
        if freeze is not None:
            if (comparison.get('evaluation_role') != 'holdout'
                    or comparison['implementation_sha256'] != freeze['implementation_sha256']
                    or any(comparison['adaptive_parameters'].get(k) != v for k, v in freeze['parameters'].items())):
                raise ValueError(f'{name}: holdout output differs from frozen implementation/parameters')
        recording = Path(comparison['recording'])
        reviews = {'baseline': Path(str(recording) + '_review'),
                   'adaptive': Path(str(recording) + '_review_adaptive_b31_c5')}
        target = output / name
        target.mkdir()
        protected = [p for folder in reviews.values() for p in folder.iterdir() if p.is_file() and p.name != '.lock']
        protected += [p for p in (comparison_root / name).rglob('*') if p.is_file()]
        protected += [recording / 'events.csv']
        sources.update({str(p): digest(p) for p in protected})
        with tempfile.TemporaryDirectory() as folder:
            sessions, human, judged = {}, {}, {}
            for method, review in reviews.items():
                snapshot = Path(folder) / method
                snapshot.mkdir()
                shutil.copyfile(review / 'annotations.json', snapshot / 'annotations.json')
                options = dict(predictions=comparison_root / name / 'adaptive',
                               sample_plan=reviews['baseline'] / 'annotations.json') if method == 'adaptive' else {}
                session = ReviewSession(recording, snapshot, **options)
                sessions[method], human[method], judged[method] = session, session.report(), session.rows()
                if human[method]['status'] != 'complete' or human[method]['sample_overall']['pending']:
                    raise ValueError(f'{name}: {method} classification incomplete')
                if method == 'adaptive' and session.state.get('require_centers') and human[method]['center_status'] != 'complete':
                    raise ValueError(f'{name}: centers incomplete')
                if [m['sampled_point_frames'] for m in human[method]['by_phase'].values()] != [100, 400, 100]:
                    raise ValueError('Expected 5/20/5 frames, all 20 markers')
                saved = json.loads((review / 'report.json').read_text())
                keys = ['sample_overall', 'by_phase', 'by_marker'] + (['localization'] if method == 'adaptive' else [])
                if any(saved[k] != human[method][k] for k in keys):
                    raise ValueError(f'{name}: saved report differs from recomputation')
                shutil.copyfile(review / 'annotations.json', target / f'{method}_annotations.json')
                write_json(target / f'{method}_human_report.json', human[method])
                write_csv(target / f'{method}_review_rows.csv', judged[method])
            if sessions['baseline'].state['plan'] != sessions['adaptive'].state['plan']:
                raise ValueError('Review plans differ')
            session = sessions['adaptive']
            spec = session.state['plan']['visual_phase_spec']
            if spec != comparison['visual_phase_spec']:
                raise ValueError('Comparison and review boundaries differ')
            start, end = spec['start_index'], spec['end_index']
            bounds = {'whole': (0, len(session.frames)), 'before': (0, start),
                      'intervention': (start, end), 'after': (end, len(session.frames))}
            times = np.array([int(f['monotonic_ns']) for f in session.frames], dtype=np.int64)
            ref = np.load(recording / 'reference_px.npy', allow_pickle=False)
            trial = dict(id=name, split=split, visual_phase_spec=spec,
                         baseline_replay_audit=comparison['baseline_replay_audit'], methods={})
            for method in ('baseline', 'adaptive'):
                tracks = read_rows(comparison_root / name / method / 'tracks.csv')
                method_frames = read_rows(comparison_root / name / method / 'frames.csv')
                if len(tracks) != len(session.frames) * session.n or len(method_frames) != len(session.frames):
                    raise ValueError('Comparison table size mismatch')
                frames = [{**f, 'candidate_count': g['candidate_count'], 'valid_count': g['valid_count']}
                          for f, g in zip(session.frames, method_frames)]
                valid = np.array([r['valid'] == '1' for r in tracks]).reshape(-1, session.n)
                if method == 'baseline':
                    np.testing.assert_array_equal(valid.ravel(), [r['valid'] == '1' for r in session.original_tracks])
                automatic = {}
                for scope, (left, right) in bounds.items():
                    auto = recorded_window(frames, tracks, session.n, session.metadata['configured_fps'], ref, left, right)
                    auto.pop('performance')  # Recorded camera timings are not new-algorithm timings.
                    automatic[scope] = auto
                    if scope != 'whole':
                        if auto['program_valid_rate'] != comparison['methods'][method]['phases'][scope]['program_valid_rate']:
                            raise ValueError('Recomputed validity differs from prior comparison')
                    selected = [r for r in judged[method] if left <= r['record_index'] < right]
                    h = metrics(selected)
                    entry = flatten(name, method, scope, auto, h, comparison['methods'][method], split=split)
                    pre_h = human[method]['by_phase']['干扰前']['correct_tracking_rate']
                    pre_a = comparison['methods'][method]['phases']['before']['program_valid_rate']
                    entry['human_correct_drop_from_pre_pp'] = 100 * (pre_h - h['correct_tracking_rate'])
                    entry['program_valid_drop_from_pre_pp'] = 100 * (pre_a - auto['program_valid_rate'])
                    rows.append(entry)
                    for m in auto['per_marker']:
                        hm = metrics([r for r in selected if r['marker_id'] == m['marker_id']])
                        markers.append(dict(id=name, method=method, scope=scope, marker_id=m['marker_id'],
                            program_valid_rate=m['program_valid_rate'], loss_episode_count=m['loss_episode_count'],
                            longest_invalid_frames=m['longest_invalid_run_frames'], longest_loss_s=m['longest_observed_loss_s'],
                            consecutive_valid_step_mean_px=m['consecutive_valid_step_px']['mean'],
                            consecutive_valid_step_p95_px=m['consecutive_valid_step_px']['p95'],
                            human_correct_rate=hm['correct_tracking_rate'], human_missed_rate=hm['missed_tracking_rate'],
                            human_wrong_rate=hm['wrong_tracking_rate']))
                rec = {'all': recovery_after_boundary(valid.all(axis=1), times, start, end),
                       **{str(j): recovery_after_boundary(valid[:, j], times, start, end) for j in range(session.n)}}
                recovery_rows.extend(dict(id=name, method=method, marker_id=j, **v) for j, v in rec.items())
                variants = [float(valid[a:b].mean()) for a in spec['start_transition_range_indices']
                            for b in spec['end_transition_range_indices'] if 0 < a < b < len(frames)]
                trial['methods'][method] = dict(automatic=automatic, human=human[method], recovery=rec,
                    timing={k: v for k, v in comparison['methods'][method].items() if k.startswith('offline_')},
                    boundary_sensitivity=dict(min_program_valid=min(variants), max_program_valid=max(variants)))
            for scope, (left, right) in bounds.items():
                old = [r for r in judged['baseline'] if left <= r['record_index'] < right]
                new = [r for r in judged['adaptive'] if left <= r['record_index'] < right]
                transitions.append(dict(id=name, scope=scope, counts=paired_labels(old, new)))
                loc = localization_metrics(new)
                flat = dict(id=name, group=name.split('-')[0], scope=scope, role='auxiliary',
                            centered_points=loc['centered_points'], invalid_with_center=loc['invalid_with_center'])
                flat.update({f'adaptive_{k}': v for k, v in loc['current_valid'].items()})
                for method, stats in loc['paired_both_valid'].items():
                    flat.update({f'paired_{method}_{k}': v for k, v in stats.items()})
                flat['paired_mean_difference_adaptive_minus_original_px'] = paired_center_difference(loc)
                center_rows.append(flat)
            for r in judged['adaptive']:
                if r['error_px'] is not None and r['error_px'] > 10:
                    i = r['record_index']
                    positions = np.array([[float(t['x_px']), float(t['y_px'])]
                                          for t in session.tracks[i * session.n:(i+1) * session.n]])
                    nearest = int(np.linalg.norm(positions - [r['center_x_px'], r['center_y_px']], axis=1).argmin())
                    flags.append(dict(id=name, **r, nearest_output_marker_id=nearest,
                                      reason='Center-output distance >10px: inspect identity/click; no automatic exclusion or relabeling'))
            write_json(target / 'evaluation.json', trial)
            shutil.copyfile(cmp_path, target / 'comparison_snapshot.json')
        print(name, 'validated and archived (source review unchanged)', flush=True)
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f'Source changed during evaluation; rerun to a fresh directory: {path}')
    groups = []
    for group in ('DS01', 'P01'):
        for method in ('baseline', 'adaptive'):
            for scope in ('whole', *PHASES):
                selected = [r for r in rows if r['group'] == group and r['method'] == method and r['scope'] == scope]
                entry = dict(group=group, method=method, scope=scope, recordings=len(selected))
                for key in ('program_valid_rate', 'all_markers_valid_frame_rate', 'human_correct_rate',
                            'human_missed_rate', 'human_wrong_rate', 'max_single_marker_loss_s',
                            'whole_clip_offline_tracking_ms_mean', 'whole_clip_offline_processing_ms_mean'):
                    stats = aggregate([r[key] for r in selected])
                    entry[key + '_mean'], entry[key + '_sample_sd'] = stats['mean'], stats['sample_sd']
                for key in ('human_sample_count', 'human_eligible', 'human_correct_count', 'human_wrong_count',
                            'human_missed_count', 'point_frames', 'invalid_point_frames'):
                    entry[key + '_sum'] = sum(r[key] for r in selected)
                groups.append(entry)
    write_csv(output / 'all_and_phases.csv', rows)
    write_csv(output / 'per_marker.csv', markers)
    write_csv(output / 'recovery.csv', recovery_rows)
    write_csv(output / 'localization_auxiliary.csv', center_rows)
    write_csv(output / 'center_quality_flags.csv', flags)
    write_csv(output / 'groups.csv', groups)
    write_json(output / 'paired_human_transitions.json', transitions)
    summary = dict(evaluation_date='2026-12-12', scope=f'{len(ids)} {split} recordings only',
                   records=list(ids), groups=groups, metrics=rows, localization_auxiliary=center_rows,
                   center_quality_flags=flags,
                   human_point_frames=sum(r['human_sample_count'] for r in rows if r['method'] == 'adaptive' and r['scope'] == 'whole'),
                   centered_point_frames=sum(r['centered_points'] for r in center_rows if r['scope'] == 'whole'),
                   primary_endpoints=['human_correct_rate', 'human_missed_rate', 'human_wrong_rate',
                                      'program_valid_rate', 'loss/recovery', 'offline_processing_time'],
                   localization_role='auxiliary only where annotated; missing centers have null distances, not zero; no annotation-repeatability measurement',
                   aggregation='equal weight per recording; sample SD across recordings; no independent-point significance claim')
    write_json(output / 'summary.json', summary)
    sources.update({str(ROOT / file): digest(ROOT / file) for file in (
        'scripts/summarize_adaptive_reviews.py', 'utils/sensor_review.py', 'utils/experiment_metrics.py',
        'utils/sensor_evaluation.py')})
    write_json(output / 'provenance.json', {'source_sha256': sources,
        'artifact_sha256': {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('development', 'holdout'), default='development')
    parser.add_argument('--comparison-root', type=Path)
    args = parser.parse_args()
    default_root = ('adaptive_development_20261211_b31_c5' if args.split == 'development'
                    else 'adaptive_holdout_20261212_b31_c5')
    summarize(args.output, args.comparison_root or ROOT / 'docs/experiments/results' / default_root, split=args.split)
