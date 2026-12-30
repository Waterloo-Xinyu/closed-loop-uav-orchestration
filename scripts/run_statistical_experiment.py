"""Reproducible multi-seed extension for the existing UAVDT simulator.

The policy, simulator, data selection, and success rule are copied unchanged.
Run --help for arguments. Write new results to a separate output directory.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd
import yaml

EPISODE_KEYS = ["sequence", "target_id", "start_frame", "end_frame"]
_WORKER_CFG = None
_WORKER_EPISODES = None

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def parse_seeds(value):
    if ":" in value:
        first, last = map(int, value.split(":"))
        values = list(range(first, last))
    else:
        values = [int(v) for v in value.split(",")]
    if not values or min(values) < 0 or len(values) != len(set(values)):
        raise ValueError("Supply non-negative, distinct seeds; a:b excludes b.")
    return values

def init_worker(snapshot, cfg, episodes):
    global _WORKER_CFG, _WORKER_EPISODES
    sys.path.insert(0, snapshot)
    _WORKER_CFG, _WORKER_EPISODES = cfg, episodes

def run_seed(seed):
    from src.policies import build_default_policies
    from src.simulator import SearchTrackingSimulator
    cfg = _WORKER_CFG
    cfg.evaluation.random_seed = seed
    simulator = SearchTrackingSimulator(cfg)
    records = []
    for episode in _WORKER_EPISODES:
        # Construct fresh policy instances for each paired scenario.
        for name, policy in build_default_policies(cfg).items():
            result = simulator.rollout(episode, policy, name)
            record = result.to_record()
            record.update(seed=seed, sequence=episode.sequence,
                          target_id=episode.target_id,
                          start_frame=episode.start_frame, end_frame=episode.end_frame)
            records.append(record)
    return records

def atomic_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="0:30", help="0:30 = integers 0 through 29")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root, out = args.project_root.resolve(), args.out_dir.resolve()
    protocol_path = out / "protocol.json"
    old = None
    if out.exists() and any(out.iterdir()):
        if not args.resume or not protocol_path.exists():
            parser.error("Output exists: choose a new directory, or use --resume with matching inputs.")
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "reproduction"
    source_files = sorted((root / "src").glob("*.py"))
    if not source_files:
        parser.error("No src/*.py files under --project-root")
    source_hashes = {str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in source_files}
    if old and old["source_sha256"] != source_hashes:
        raise ValueError("Source changed since this run; use a new output directory.")
    if not old:
        (snapshot / "src").mkdir(parents=True)
        for p in source_files:
            shutil.copy2(p, snapshot / "src" / p.name)
        for name in ["run_statistical_experiment.py", "analyze_statistical_experiment.py"]:
            p = Path(__file__).parent / name
            if p.exists():
                shutil.copy2(p, snapshot / name)
    sys.path.insert(0, str(snapshot))
    from src.evaluate import load_config
    from src.dataset_uavdt import UAVDTDataset

    cfg = load_config(str(args.config.resolve()), args.dataset_root, str(out))
    cfg.evaluation.plot = False
    cfg.evaluation.random_seed = seeds[0]
    effective = json.loads(json.dumps(asdict(cfg)))
    dataset = UAVDTDataset(cfg.dataset)
    episodes = dataset.build_episodes()
    manifest = pd.DataFrame([
        dict(sequence=e.sequence, target_id=e.target_id, start_frame=e.start_frame,
             end_frame=e.end_frame, num_frames=e.num_frames)
        for e in episodes
    ])
    if manifest.duplicated(EPISODE_KEYS).any():
        raise ValueError("Duplicate full episode identifiers.")
    for e in episodes:
        frames = e.target_df.frame_index.astype(int).tolist()
        path_frames = [int(p.stem[3:]) for p in e.frame_paths]
        if frames != path_frames:
            raise ValueError(f"Image / annotation frame mismatch in {e.sequence}/{e.target_id}")
    sequence_ids = sorted(manifest.sequence.unique().tolist())
    data_hashes = {}
    for seq in sequence_ids:
        for p in [dataset.attr_dir / (seq + "_attr.txt"), dataset.gt_dir / (seq + "_gt_whole.txt")]:
            data_hashes[str(p.relative_to(dataset.root)).replace("\\", "/")] = sha256(p)
    manifest_text = manifest.to_csv(index=False, lineterminator="\n")
    fingerprint = hashlib.sha256(json.dumps(
        dict(config=effective, seeds=seeds, source=source_hashes, data=data_hashes,
             manifest=manifest_text), sort_keys=True).encode()).hexdigest()
    if old and old["run_fingerprint"] != fingerprint:
        raise ValueError("Configuration, seeds, data, or cohort changed; cannot resume.")
    protocol = dict(
        created_utc=old["created_utc"] if old else datetime.now(timezone.utc).isoformat(),
        status="running", run_fingerprint=fingerprint, source_project=str(root),
        seeds=seeds, num_seeds=len(seeds), candidate_sequences=dataset.list_sequences(),
        included_sequences=sequence_ids, num_sequences=len(sequence_ids),
        num_unique_episodes=len(episodes), paired_scenarios=len(episodes)*len(seeds),
        trials_per_policy=len(episodes)*len(seeds),
        source_sha256=source_hashes, annotation_and_attribute_sha256=data_hashes,
        effective_config=effective,
        runtime=dict(python=sys.version, platform=platform.platform(),
                     numpy=np.__version__, pandas=pd.__version__),
        analysis_plan=dict(
            primary_estimand="Pooled mission success probability and mean energy over every trial (including failures).",
            primary_ci="95% percentile sequence-cluster bootstrap, 20000 resamples, analysis seed 20260920; all methods/trials within a sequence resampled together.",
            primary_test="Two-sided paired sequence-block label swap (sign flip of sequence sum differences); exact when <=20 nonzero blocks, otherwise 99999 random permutations.",
            multiplicity="Holm family-wise adjustment over six tests: success and energy vs each of three baselines.",
            seed_stability="Per-seed benchmark summaries, SD/range and paired differences; descriptive, conditional on the fixed cohort.",
            assumptions="Sequences are independent clusters. Block labels are exchangeable under the sharp paired null (equivalently symmetric block differences for sign-flip inference).",
            limitations="Selected train-split sequences are not a random sample of all UAVDT; annotations drive a perception proxy. Seed repetitions do not create new sequences.",
            randomization="Original simulator: episode/seed SHA256 controls shared channel, edge-load and view/role biases. Later perception/propagation noise consumes an action-dependent RNG stream; not fully frame-aligned common noise.",
        ),
    )
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out / "effective_config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    (out / "episode_manifest.csv").write_text(manifest_text, encoding="utf-8")
    per_seed = out / "per_seed"
    per_seed.mkdir(exist_ok=True)
    pending = [s for s in seeds if not (per_seed / f"seed_{s:05d}.csv").exists()]
    print(f"{len(sequence_ids)} sequences; {len(episodes)} episodes; {len(seeds)} seeds; "
          f"{len(episodes)*len(seeds)} paired scenarios; {len(pending)} seeds pending", flush=True)
    started = time.perf_counter()
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker, initargs=(str(snapshot), cfg, episodes)
    ) as pool:
        futures = {pool.submit(run_seed, s): s for s in pending}
        for completed, future in enumerate(cf.as_completed(futures), 1):
            seed = futures[future]
            rows = future.result()
            frame = pd.DataFrame(rows)
            atomic_csv(frame, per_seed / f"seed_{seed:05d}.csv")
            print(f"Completed seed {seed}: {completed}/{len(pending)}; "
                  f"elapsed {time.perf_counter()-started:.1f}s", flush=True)
    frame = pd.concat([pd.read_csv(per_seed / f"seed_{s:05d}.csv") for s in seeds], ignore_index=True)
    if len(frame) != len(episodes)*len(seeds)*4:
        raise ValueError("Unexpected trial count in completed run")
    keys = ["seed"] + EPISODE_KEYS + ["policy"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicated trial keys")
    atomic_csv(frame.sort_values(keys), out / "trial_results.csv")
    protocol.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                    num_policy_evaluations=len(frame), trial_results_sha256=sha256(out / "trial_results.csv"))
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("Complete. Analyze trial_results.csv with analyze_statistical_experiment.py.", flush=True)

if __name__ == "__main__":
    main()
