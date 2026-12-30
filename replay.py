"""Replay the four methods using only the distributed simulation inputs."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

from prepare_inputs import BASE, FEATURES
from src.evaluate import load_config
from src.simulator import SearchTrackingSimulator
from src.policies import build_default_policies

ORDER = ['seed', 'sequence', 'target_id', 'start_frame', 'end_frame', 'policy']


@dataclass
class Mission:
    sequence: str
    target_id: int
    start_frame: int
    end_frame: int
    num_frames: int
    inputs: pd.DataFrame


class FeatureSimulator(SearchTrackingSimulator):
    def _build_target_features(self, episode):
        return episode.inputs


def run(seed):
    cfg = load_config(str(BASE/'configs/experiment.yaml'), None, None)
    cfg.evaluation.random_seed = seed
    simulator = FeatureSimulator(cfg)
    missions = pd.read_csv(BASE/'results/episode_manifest.csv')
    with np.load(BASE/'data/inputs.npz', allow_pickle=False) as a:
        cube = a['inputs']
        assert list(a['columns']) == FEATURES
    assert cube.shape == (len(missions), cfg.dataset.min_track_length, len(FEATURES))
    records = []
    for fields, x in zip(missions.to_dict('records'), cube):
        episode = Mission(**fields, inputs=pd.DataFrame(x, columns=FEATURES))
        for name, policy in build_default_policies(cfg).items():
            record = simulator.rollout(episode, policy, name).to_record()
            record['seed'] = seed
            records.append(record)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--quick', action='store_true', help='Run just the first seed as a smoke test.')
    p.add_argument('--out', type=Path, default=Path('build/replay'))
    args = p.parse_args()
    if args.workers < 1:
        p.error('Specify a positive worker count.')
    reference = BASE/'results'
    if args.out.resolve() == reference.resolve():
        p.error('Choose an output directory other than the archive.')
    meta = json.loads((reference/'protocol.json').read_text(encoding='utf8'))
    seeds = meta['seeds'][:1] if args.quick else meta['seeds']
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed, records in zip(seeds, pool.map(run, seeds)):
            rows.extend(records)
            print(f'Completed seed {seed} ({len(rows)} trials)', flush=True)
    trial_table = pd.DataFrame(rows).sort_values(ORDER).reset_index(drop=True)
    control = pd.read_csv(reference/'trial_results.csv')
    control = control[control.seed.isin(seeds)].sort_values(ORDER).reset_index(drop=True)
    trial_table = trial_table[control.columns]
    pd.testing.assert_frame_equal(trial_table.drop(columns='energy_j'),
                                  control.drop(columns='energy_j'), check_dtype=False, check_exact=True)
    diff = abs(trial_table.energy_j - control.energy_j)
    np.testing.assert_allclose(diff, 0.0, rtol=0, atol=1e-9)
    print(f'{len(rows)} trials verified. Maximum absolute energy difference: {diff.max():.3g} J.')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.quick:
        trial_table.to_csv(args.out/'quick_seed_0.csv', index=False)
        return
    target = args.out/'trial_results.csv'
    trial_table.to_csv(target, index=False)
    shutil.copyfile(reference/'episode_manifest.csv', args.out/'episode_manifest.csv')
    meta['trial_results_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    meta['description'] = 'Replay from six precomputed features per frame, verified against the archived trial records.'
    for key in ('created_utc', 'completed_utc', 'runtime'):
        meta.pop(key, None)
    (args.out/'protocol.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
