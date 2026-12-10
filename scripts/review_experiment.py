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
    args = parser.parse_args()
    entry = by_id[args.experiment]
    command = [sys.executable, str(root / 'scripts/review_recording.py'),
               str(root / 'data/standalone/recordings' / entry['recording']),
               '--phase-spec', str(boundary_dir / entry['phase_spec']), '--port', str(args.port)]
    if args.prepare_only:
        command.append('--prepare-only')
    try:
        return subprocess.call(command, cwd=root)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
