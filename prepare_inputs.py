"""Build the simulation features from a local copy of UAVDT, with no pixel decoding."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from src.evaluate import load_config
from src.dataset_uavdt import UAVDTDataset
from src.simulator import SearchTrackingSimulator

BASE = Path(__file__).resolve().parent
FEATURES = ['area_frac', 'center_dist', 'speed', 'jerk', 'occlusion_norm', 'oov_penalty']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', required=True)
    p.add_argument('--output', type=Path, default=Path('build/inputs.npz'))
    args = p.parse_args()
    cfg = load_config(str(BASE / 'configs/experiment.yaml'), args.dataset_root, None)
    dataset = UAVDTDataset(cfg.dataset)
    model = SearchTrackingSimulator(cfg)
    metadata = json.loads((BASE/'results/protocol.json').read_text(encoding='utf8'))
    for path, digest in metadata['annotation_and_attribute_sha256'].items():
        if hashlib.sha256((dataset.root / path).read_bytes()).hexdigest() != digest:
            raise ValueError('Input differs from the archived version: ' + path)
    manifest = pd.read_csv(BASE/'results/episode_manifest.csv')
    episodes = dataset.build_episodes()
    if len(episodes) != len(manifest):
        raise ValueError('Incomplete mission set')
    arrays = []
    for row, ep in zip(manifest.itertuples(), episodes):
        key = (ep.sequence, ep.target_id, ep.start_frame, ep.end_frame, ep.num_frames)
        expected = (row.sequence, row.target_id, row.start_frame, row.end_frame, row.num_frames)
        if key != expected or [int(f.stem[3:]) for f in ep.frame_paths] != ep.target_df.frame_index.tolist():
            raise ValueError(f'Mission mismatch at {expected}')
        arrays.append(model._build_target_features(ep)[FEATURES].to_numpy(dtype=np.float64))
    cube = np.stack(arrays)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, inputs=cube, columns=np.array(FEATURES))
    print('Verified source hashes and frame identities. Saved', cube.shape, 'to', args.output)
    shipped = BASE/'data/inputs.npz'
    if shipped.exists() and args.output.resolve() != shipped:
        with np.load(shipped, allow_pickle=False) as a:
            np.testing.assert_array_equal(cube, a['inputs'])
            print('Rebuilt inputs match the distributed features exactly.')


if __name__ == '__main__':
    main()
