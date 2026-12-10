"""Archive validated manual judgments and recorded tracking metrics, without changing sources."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.sensor_review import ReviewSession, metrics
from utils.sensor_evaluation import stationary_metrics
from utils.experiment_metrics import recorded_window, recovery_after_boundary

ROOT = Path(__file__).resolve().parents[1]
BOUNDARIES = ROOT / 'docs/experiments/results/visual_boundaries'
PHASES = ['干扰前', '干扰1', '干扰1结束后']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def registry():
    with (ROOT / 'docs/experiments/results/B01/summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        records = [dict(id=r['trial'], recording=r['recording'], group='B01', split='baseline') for r in csv.DictReader(stream)]
    for entry in json.loads((BOUNDARIES / 'manifest.json').read_text())['records']:
        records.append({**entry, 'group': entry['id'].split('-')[0],
                        'split': 'development' if int(entry['id'].split('-')[1]) <= 2 else 'held_out'})
    return records


def archive_trial(entry, output):
    recording = ROOT / 'data/standalone/recordings' / entry['recording']
    review = recording.with_name(recording.name + '_review')
    source_annotation = review / 'annotations.json'
    original_annotation_hash = digest(source_annotation)
    original_event_hash = digest(recording / 'events.csv')
    target = output / entry['id']
    if target.exists():
        raise ValueError(f'Archive exists, choose a new output: {target}')
    with tempfile.TemporaryDirectory() as temporary:
        snapshot = Path(temporary)
        shutil.copyfile(source_annotation, snapshot / 'annotations.json')
        # Validates every PNG and CSV, fingerprint, visual plan, and label legality.
        # The working review is never opened for writing.
        session = ReviewSession(recording, snapshot)
        human = session.report()
        if human['status'] != 'complete' or human['sample_overall']['pending']:
            raise ValueError(f"{entry['id']}: manual review incomplete")
        expected = [100, 400, 100] if entry['group'] != 'B01' else [200]
        actual = [v['sampled_point_frames'] for v in human['by_phase'].values()]
        if actual != expected:
            raise ValueError(f"{entry['id']}: wrong phase sample counts: {actual}")
        spec = session.state['plan'].get('visual_phase_spec')
        if entry['group'] != 'B01':
            if spec != json.loads((BOUNDARIES / entry['phase_spec']).read_text()):
                raise ValueError('Review does not use registered visual boundaries')
        saved_report = json.loads((review / 'report.json').read_text())
        for key in ['sample_overall', 'by_phase', 'by_marker', 'correct_rate_drop_from_baseline_percentage_points']:
            if saved_report[key] != human[key]:
                raise ValueError(f'{entry["id"]}: saved human report is stale: {key}')
        f, tracks, n = session.frames, session.tracks, session.n
        times = np.array([int(row['monotonic_ns']) for row in f], dtype=np.int64)
        valid = np.array([row['valid'] == '1' for row in tracks]).reshape(len(f), n)
        positions = np.array([[float(row['x_px']), float(row['y_px'])] for row in tracks]).reshape(len(f), n, 2)
        reference = np.load(recording / 'reference_px.npy', allow_pickle=False)
        fps = session.metadata['configured_fps']
        full = recorded_window(f, tracks, n, fps, reference)
        phase_reports = {}
        recovery = None
        if spec:
            start, end = spec['start_index'], spec['end_index']
            for phase, left, right in zip(PHASES, [0, start, end], [start, end, len(f)]):
                phase_reports[phase] = recorded_window(f, tracks, n, fps, reference, left, right)
            recovery = {'boundary_source': 'visual image estimate, not force/contact ground truth',
                        'end_record_index_inclusive_in_post_window': end,
                        'all_markers': recovery_after_boundary(valid.all(axis=1), times, start, end),
                        'per_marker': [{'marker_id': j, **recovery_after_boundary(valid[:, j], times, start, end)} for j in range(n)]}
        stationary = []
        if entry['group'] == 'B01':
            elapsed = (times - times[0]) / 1e9
            stationary = stationary_metrics([(0, float(elapsed[-1]))], elapsed, valid, positions)
        # Boundary ranges describe visual ambiguity; show its effect on program validity only.
        sensitivity = None
        if spec:
            variants = [float(valid[a:b].mean()) for a in spec['start_transition_range_indices']
                        for b in spec['end_transition_range_indices'] if 0 < a < b < len(f)]
            sensitivity = {'intervention_program_valid_rate_min': min(variants),
                           'intervention_program_valid_rate_max': max(variants),
                           'note': 'Candidate boundary combinations; not confidence intervals.'}
        previous = ROOT / f"docs/experiments/results/{entry['group']}/acquisition_check.json"
        replay_note = None
        if previous.is_file():
            prior = next(r for r in json.loads(previous.read_text())['recordings'] if r['recording'] == entry['recording'])
            replay_note = prior.get('strict_replay_matches', prior.get('replay_matches'))
        report = {'version': 1, 'id': entry['id'], 'group': entry['group'], 'split': entry['split'],
                  'recording': str(recording), 'integrity_passed': True,
                  'previous_strict_replay_matches': replay_note,
                  'evaluation_source': 'Saved online tracking outputs; no re-tracking or algorithm change in this evaluation.',
                  'visual_phase_spec': spec, 'all': full, 'phases': phase_reports,
                  'recovery': recovery, 'stationary': stationary,
                  'boundary_sensitivity': sensitivity, 'human': human}
        target.mkdir(parents=True)
        write_json(target / 'evaluation.json', report)
        for name in ['annotations.json', 'annotations.csv', 'report.json', 'report.txt']:
            shutil.copyfile(snapshot / name, target / name)
        for name in ['config.yaml', 'metadata.json', 'events.csv', 'reference_px.npy']:
            shutil.copyfile(recording / name, target / name)
        source_hashes = {str(recording / name): digest(recording / name) for name in
                         ['metadata.json', 'frames.csv', 'displacements.csv', 'candidates.csv', 'events.csv', 'reference_px.npy']}
        source_hashes[str(source_annotation)] = original_annotation_hash
        source_hashes[str(review / 'report.json')] = digest(review / 'report.json')
        for name in ['utils/experiment_metrics.py', 'utils/sensor_evaluation.py', 'utils/sensor_review.py',
                     'scripts/summarize_tracking_experiments.py']:
            source_hashes[str(ROOT / name)] = digest(ROOT / name)
        write_json(target / 'provenance.json', {'source_sha256': source_hashes,
                                               'artifact_sha256': {p.name: digest(p) for p in target.iterdir() if p.is_file()}})
    if digest(source_annotation) != original_annotation_hash or digest(recording / 'events.csv') != original_event_hash:
        raise ValueError('Source changed during evaluation; discard this snapshot and rerun')
    print(entry['id'], 'validated, complete review archived, phase metrics calculated', flush=True)


def flatten(entry, scope, auto, human):
    row = dict(id=entry['id'], group=entry['group'], split=entry['split'], scope=scope,
               frames=auto['frames'], span_s=auto['observed_span_s'],
               point_frames=auto['point_frames'], program_valid_rate=auto['program_valid_rate'],
               all_markers_valid_frame_rate=auto['all_markers_valid_frame_rate'],
               no_markers_valid_frame_rate=auto['no_markers_valid_frame_rate'],
               valid_point_frames=auto['valid_point_frames'], invalid_point_frames=auto['invalid_point_frames'],
               loss_episode_count=auto['any_marker_invalid']['loss_episode_count'],
               longest_invalid_frames=auto['any_marker_invalid']['longest_invalid_run_frames'],
               longest_observed_loss_s=auto['any_marker_invalid']['longest_observed_loss_s'],
               host_read_fps=auto['performance']['host_read_fps'],
               candidate_count_mean=auto['candidates']['count']['mean'],
               candidate_count_p95=auto['candidates']['count']['p95'],
               candidate_above_reference_frame_rate=auto['candidates']['above_reference_count_frame_rate'],
               candidate_below_reference_frame_rate=auto['candidates']['below_reference_count_frame_rate'],
               valid_displacement_mean_px=auto['valid_displacement_from_reference_px']['mean'])
    for name, dist in auto['performance']['timing_ms'].items():
        row[name + '_mean'], row[name + '_p95'] = dist['mean'], dist['p95']
    for key in ['sampled_point_frames', 'pending', 'eligible_visible_point_frames', 'correct_tracking_rate',
                'wrong_tracking_rate', 'missed_tracking_rate', 'correct_among_judged_visible_valid_outputs',
                'excluded_or_pending_rate', 'invisible_but_program_valid_rate']:
        row['human_' + key] = human[key]
    row.update({'human_' + k + '_count': v for k, v in human['counts'].items()})
    return row


def aggregate(values):
    values = [v for v in values if v is not None]
    return {'n': len(values), 'mean': float(np.mean(values)) if values else None,
            'sample_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None}


def summarize(output):
    entries = registry()
    reports = [json.loads((output / e['id'] / 'evaluation.json').read_text()) for e in entries]
    rows, marker_rows, recovery_rows = [], [], []
    for entry, report in zip(entries, reports):
        scopes = {'全段': report['all'], **report['phases']}
        human_rows = json.loads((output / entry['id'] / 'annotations.json').read_text())
        with (output / entry['id'] / 'annotations.csv').open(newline='') as stream:
            judged = list(csv.DictReader(stream))
        for scope, auto in scopes.items():
            human = report['human']['sample_overall'] if scope == '全段' else report['human']['by_phase'][scope]
            row = flatten(entry, scope, auto, human)
            if scope != '全段':
                row['program_valid_drop_from_pre_pp'] = 100 * (report['phases']['干扰前']['program_valid_rate'] - auto['program_valid_rate'])
                baseline_rate = report['human']['by_phase']['干扰前']['correct_tracking_rate']
                row['human_correct_drop_from_pre_pp'] = (100 * (baseline_rate - human['correct_tracking_rate'])
                                                       if baseline_rate is not None and human['correct_tracking_rate'] is not None else None)
            if report['stationary'] and scope == '全段':
                rms = [m['position_rms_about_mean_px'] for m in report['stationary'][0]['per_marker']]
                row['stationary_rms_mean_px'] = float(np.mean([x for x in rms if x is not None]))
            rows.append(row)
            for marker in auto['per_marker']:
                selected = [{'label': j['label'] or None, 'valid': j['valid'] == 'True'} for j in judged
                            if int(j['marker_id']) == marker['marker_id'] and (scope == '全段' or j['phase'] == scope)]
                h = metrics(selected)
                marker_rows.append({'id': entry['id'], 'scope': scope, 'marker_id': marker['marker_id'],
                                    **{k: marker[k] for k in ['program_valid_rate', 'loss_episode_count', 'longest_invalid_run_frames', 'longest_observed_loss_s']},
                                    'human_correct_rate': h['correct_tracking_rate'], 'human_missed_rate': h['missed_tracking_rate'],
                                    'human_wrong_rate': h['wrong_tracking_rate'], **{'human_' + k: v for k, v in h['counts'].items()}})
        if report['recovery']:
            recovery_rows.append({'id': entry['id'], 'marker': 'all', **report['recovery']['all_markers']})
            for r in report['recovery']['per_marker']:
                recovery_rows.append({'id': entry['id'], 'marker': r['marker_id'], **{k: v for k, v in r.items() if k != 'marker_id'}})
    groups, group_rows = [], []
    keys = ['program_valid_rate', 'all_markers_valid_frame_rate', 'human_correct_tracking_rate',
            'human_wrong_tracking_rate', 'human_missed_tracking_rate', 'human_correct_drop_from_pre_pp',
            'program_valid_drop_from_pre_pp', 'tracking_ms_mean', 'processing_ms_mean', 'host_read_fps']
    for group in ['B01', 'DS01', 'P01']:
        for split in (['all'] if group == 'B01' else ['all', 'development', 'held_out']):
            for scope in (['全段'] if group == 'B01' else ['全段', *PHASES]):
                selected = [r for r in rows if r['group'] == group and r['scope'] == scope and (split == 'all' or r['split'] == split)]
                stats = {k: aggregate([r.get(k) for r in selected]) for k in keys}
                item = {'group': group, 'split': split, 'scope': scope, 'recordings': len(selected), 'statistics': stats,
                        'human_counts': {k: sum(r['human_' + k + '_count'] for r in selected) for k in ['correct', 'wrong', 'missed', 'invisible', 'unsure']},
                        'human_sample_point_frames': sum(r['human_sampled_point_frames'] for r in selected)}
                groups.append(item)
                group_rows.append({'group': group, 'split': split, 'scope': scope, 'recordings': len(selected),
                                   **{k + '_' + suffix: v[suffix] for k, v in stats.items() for suffix in ['mean', 'sample_sd']},
                                   **item['human_counts'], 'human_sample_point_frames': item['human_sample_point_frames']})
    write_json(output / 'summary.json', {'evaluation_date': '2026-12-11', 'recordings': len(entries),
                                        'human_point_frames': sum(r['human_sampled_point_frames'] for r in rows if r['scope'] == '全段'),
                                        'rows': rows, 'groups': groups})
    write_csv(output / 'all_recordings.csv', [r for r in rows if r['scope'] == '全段'])
    write_csv(output / 'phases.csv', [r for r in rows if r['scope'] != '全段'])
    write_csv(output / 'per_marker.csv', marker_rows)
    write_csv(output / 'recovery.csv', recovery_rows)
    write_csv(output / 'groups.csv', group_rows)
    print('SUMMARY:', len(entries), 'recordings;', sum(r['human_sampled_point_frames'] for r in rows if r['scope'] == '全段'), 'reviewed point-frames', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New archive directory outside recordings')
    parser.add_argument('--group', choices=['B01', 'DS01', 'P01'])
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT / 'data/standalone/recordings'):
        parser.error('Archive must be outside original recordings and reviews')
    output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(output)
    else:
        for entry in registry():
            if args.group is None or entry['group'] == args.group:
                archive_trial(entry, output)


if __name__ == '__main__':
    main()
