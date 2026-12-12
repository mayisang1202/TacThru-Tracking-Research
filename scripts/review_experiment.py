"""Open a registered experiment's review using its inspected image boundaries."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    boundary_dir = root / 'docs/experiments/results/visual_boundaries'
    entries = json.loads((boundary_dir / 'manifest.json').read_text(encoding='utf-8'))['records']
    by_id = {entry['id']: entry for entry in entries}
    parser = argparse.ArgumentParser(description='按实验编号启动核对；加载已登记的图像边界与 5/20/5 抽样')
    parser.add_argument('experiment', choices=by_id)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--method', choices=['original', 'adaptive'], default='original',
                        help='adaptive 沿用原人工抽样帧；开发集要求中心，六段留出集只要求分类')
    args = parser.parse_args()
    entry = by_id[args.experiment]
    command = [sys.executable, str(root / 'scripts/review_recording.py'),
               str(root / 'data/standalone/recordings' / entry['recording']),
               '--port', str(args.port)]
    if args.method == 'adaptive':
        development = args.experiment in ('DS01-1', 'DS01-2', 'P01-1', 'P01-2')
        result_set = ('adaptive_development_20261211_b31_c5' if development
                      else 'adaptive_holdout_20261212_b31_c5')
        predictions = root / 'docs/experiments/results' / result_set / args.experiment / 'adaptive'
        if not (predictions / 'tracks.csv').exists():
            parser.error(f'该录像尚无已准备的自适应算法输出：{predictions}')
        rec = root / 'data/standalone/recordings' / entry['recording']
        command += ['--predictions', str(predictions), '--sample-plan', str(rec) + '_review/annotations.json',
                    '--output', str(rec) + '_review_adaptive_b31_c5']
        if development:
            command.append('--require-centers')
    else:
        command += ['--phase-spec', str(boundary_dir / entry['phase_spec'])]
    if args.prepare_only:
        command.append('--prepare-only')
    try:
        return subprocess.call(command, cwd=root)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
