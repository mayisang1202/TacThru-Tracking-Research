"""Reproduce LD01 diagnostics from the two recordings, without changing the tracker."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.check_recording import read_rows
from scripts.review_recording import ReviewImages
from utils.proc_utils import match_keypoints


def norm(v):
    return np.linalg.norm(v, axis=-1)


def cores(frames, ref, threshold):
    # Non-overlapping 39x39 patches around saved IDs, independent of estimated tracks.
    xy = np.full((len(frames), len(ref), 2), np.nan)
    for j, (x, y) in enumerate(np.rint(ref).astype(int)):
        for i, frame in enumerate(frames):
            mask = frame[y-19:y+20, x-19:x+20] < threshold
            _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            good = [h for h, (u, v, w, b, size) in enumerate(stats) if h and 8 <= size <= 75
                    and 3 <= w <= 12 and 4 <= b <= 15 and u*v > 0 and u+w < 39 and v+b < 39]
            if len(good) == 1:
                xy[i, j] = centers[good[0]] + [x-19, y-19]
    return xy


def save(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(float(v), 5) if np.isfinite(v) else '') if isinstance(v, float) else v
                             for k, v in row.items()})


def audit(key, out):
    spec = json.loads((HERE / f'{key}_boundaries.json').read_text())
    folder = ROOT / 'data/standalone/recordings' / spec['recording']
    comparison = HERE / folder.name
    report = json.loads((comparison / 'comparison.json').read_text())
    assert report['visual_phase_spec'] == spec and report['adaptive_replay_matches_recording']
    frames = read_rows(folder / 'frames.csv')
    t = np.array([float(f['elapsed_s']) for f in frames])
    meta = json.loads((folder / 'metadata.json').read_text())
    model = ReviewImages(SimpleNamespace(metadata=meta, recording=folder, frames=frames))
    ref = np.array(model.reference)
    img = []
    for name, value in report['source_sha256'].items():
        if not name.startswith('raw/'):
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == value
    for row in frames:
        data = (folder / row['raw_file']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row['sha256']
        frame = model.preprocess(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        img.append(frame.sum(axis=2, dtype=np.int16))
    centers = {cut: cores(img, ref, cut) for cut in (85, 75, 95)}
    p = centers[85]
    steps = norm(p[1:] - p[:-1])
    with np.load(folder / 'initial_tracker.npz') as state:
        initial = state['kf_x']
    for method in ('baseline', 'adaptive'):
        base = comparison / method
        rows = read_rows(base / 'tracks.csv')
        x = np.array([[r['x_px'], r['y_px']] for r in rows], dtype=np.float32).reshape(p.shape)
        valid = np.array([r['valid'] == '1' for r in rows]).reshape(p.shape[:2])
        candidates = [[] for _ in frames]
        for r in read_rows(base / 'candidates.csv'):
            candidates[int(r['record_index'])].append([float(r['x_px']), float(r['y_px'])])
        prev = np.concatenate([initial[None], x[:-1]])
        picked = np.full_like(p, np.nan)
        nearest = np.full_like(valid, np.nan, dtype=float)
        nearest_g = nearest.copy()
        details = []
        gate = meta['config']['tracking']['max_distance']
        for i, pts in enumerate(candidates):
            pts = np.array(pts, dtype=np.float32).reshape(-1, 2)
            indices, ok = match_keypoints(prev[i], pts, gate)
            np.testing.assert_array_equal(ok, valid[i])
            picked[i, ok] = pts[indices[ok]]
            if len(pts):
                dist = norm(pts[None] - p[i, :, None])
                nearest[i] = dist.min(axis=1)
                near = dist.argmin(axis=1)
                nearest_g[i] = norm(pts[near] - prev[i])
                nearest_g[i, np.isnan(nearest[i])] = np.nan
            if method == 'adaptive':
                for j in range(len(ref)):
                    details.append(dict(frame=i, seconds=t[i], marker=j, core_x=p[i,j,0], core_y=p[i,j,1],
                                        step=steps[i-1,j] if i else None, valid=int(ok[j]),
                                        assigned=int(indices[j]), assigned_g=norm(picked[i,j]-prev[i,j]),
                                        assigned_to_core=norm(picked[i,j]-p[i,j]), nearest_to_core=nearest[i,j],
                                        nearest_g=nearest_g[i,j], core_to_previous=norm(p[i,j]-prev[i,j])))
        losses = []
        for i,j in np.argwhere(~valid & np.vstack([np.ones(len(ref), bool), valid[:-1]])):
            next_good = np.flatnonzero(valid[i:,j])
            end = i+next_good[0] if len(next_good) else len(t)
            losses.append(dict(marker=j, start=i, end_exclusive=end, frames=end-i,
                               elapsed_s=t[end]-t[i] if end<len(t) else None,
                               core_to_previous_start=norm(p[i,j]-prev[i,j]), nearest_to_core_start=nearest[i,j],
                               core_missing_frames=int(np.isnan(p[i:end,j,0]).sum()),
                               near_core_frames=int((nearest[i:end,j]<=3).sum())))
        save(out/f'{key}_{method}_losses.csv', losses)
    save(out/f'{key}_motion.csv', details)
    cycles = []
    for a, cycle in enumerate(spec['cycles'], 1):
        l, r = cycle['outbound_start']['frame'], cycle['return_end']['frame']
        for cut, coords in centers.items():
            start = np.nanmedian(coords[l-5:l], axis=0)
            disp = norm(coords[l:r]-start)
            step = norm(coords[l:r]-coords[l-1:r-1])
            result = dict(cycle=a, diagnostic_cut=cut, start=l, end_exclusive=r,
                          invalid=int((~valid[l:r]).sum()), measured_pairs=int(np.isfinite(step).sum()),
                          total_pairs=step.size)
            for name, values in [('displacement',disp), ('step',step), ('assigned_g',norm(picked[l:r]-prev[l:r]))]:
                i,j = np.unravel_index(np.nanargmax(values),values.shape)
                result.update({name:values[i,j],name+'_frame':l+i,name+'_id':j})
            cycles.append(result)
    save(out/f'{key}_cycles.csv', cycles)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New diagnostic directory outside data/')
    output = parser.parse_args().output.resolve()
    if output.is_relative_to(ROOT / 'data'):
        parser.error('Keep diagnostics outside data/')
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for key in 'SF':
        audit(key, output)
