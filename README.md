# Closed-loop orchestration for multi-UAV search and tracking

This repository accompanies *Closed-Loop Task-Oriented Resource Orchestration for Embodied Agents at Wireless Network Edge*. It contains the six-UAV simulator, three baseline policies, the proposed policy, the simulation inputs, and the records used to produce Figs. 4 and 5.

**Start with the [decision rules and worked example](docs/policy.md)** for bandwidth allocation, sensing updates, and offloading. The implementation is in [src/policies.py](src/policies.py). The [configuration](configs/experiment.yaml) contains the settings used in the experiment.

## Reproduce the results

Use Python 3.13 in a fresh environment. The archived environment used Python 3.13.9. Run the commands from the repository root. The supplied data are sufficient for these steps.

~~~sh
python -m pip install -r requirements.txt
python scripts/test_statistics.py
python replay.py --quick
python replay.py --workers 4
python scripts/analyze_statistical_experiment.py --results-dir build/replay
python scripts/plot_combined.py --results-dir build/replay
python scripts/plot_fig4.py
~~~

- The quick check evaluates 94 missions under four schemes with seed 0. The full replay evaluates all 30 seeds and compares each trial with its archived counterpart. Use `--workers 1` to reduce CPU usage.
- The replay checks every mission outcome, stage-transition frame, and tracking count. It allows an absolute numerical tolerance of 1e-9 J for energy. These checks use [the trial records](results/trial_results.csv) only **after** the simulator has generated the results.
- The combined plot is written to `build/replay/fig5_combined.pdf`. For a check of Fig. 5 without rerunning the simulator, copy the `results` directory to `build/replay` and run the two analysis and plotting commands.
- Fig. 4 is a separate illustrative run for M0204, vehicle 7. The plotting script reads the four [archived frame logs](data/fig4) and writes `build/fig4/M0204_7_refined_comparison.pdf`. These logs come from the original illustrative run and are excluded from the 30-seed estimates.
- The original plots are [Fig. 4](results/fig4.pdf) and [Fig. 5](results/fig5.pdf). Font rendering may vary by platform.

## Data and interpretation

Each of the 94 missions contains 180 frames. The [mission manifest](results/episode_manifest.csv) identifies a mission by sequence, target ID, first frame, and last frame. Including the two frame indices distinguishes separate appearances of the same vehicle. The [simulation inputs](data/inputs.npz) contain six numeric features for each frame, ordered by mission as in the manifest. Replaying the experiment does not require the original videos or raw annotations.

| Method | Successful trials | Success rate, 95% CI | Mean energy in J, 95% CI |
| --- | ---: | ---: | ---: |
| Closed-loop | 2,338 / 2,820 | 82.91% [70.94, 93.26] | 103.67 [89.76, 119.14] |
| Link-aware | 2,263 / 2,820 | 80.25% [66.48, 92.03] | 115.62 [99.61, 133.68] |
| Task-aware single-domain | 2,138 / 2,820 | 75.82% [59.67, 89.93] | 140.02 [115.80, 167.05] |
| Open-loop fixed | 2,218 / 2,820 | 78.65% [63.96, 91.35] | 139.61 [119.88, 161.68] |

The point estimates pool the 2,820 trials per method, including failed missions. Energy covers sensing, communication, and computation. The simulator excludes orchestration signaling, state reporting, and reconfiguration energy. Its stopping and hold rules apply to all four methods.

For Fig. 5, the boxes show the middle 50% of mission energies. The red line marks the median. Blue dashes and the blue diamond show the mean. Whiskers reach the most extreme observations within 1.5 interquartile ranges of the lower and upper quartiles. Gray points mark observations outside the whiskers. The blue and black error bars give 95% confidence intervals for mean energy and mission success rate, respectively.

The [confidence intervals](results/summary_with_ci.csv) use 20,000 percentile bootstrap resamples of the 20 whole sequences, with analysis seed 20260920. Each selected sequence contributes all its missions, seeds, and schemes. The [six paired comparisons](results/paired_comparisons.csv) use two-sided sequence-level label swaps and a joint Holm correction. We assume independent sequences and exchangeable labels within pairs under the null hypothesis. The selected missions come from the training split. Seed repetitions measure simulation variation within this cohort.

## Rebuild the inputs from UAVDT (optional)

The benchmark is credited to D. Du et al., *The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking*, ECCV 2018. See the [project page](https://sites.google.com/site/daviddo0323/projects/uavdt) and [dataset description and download links](https://datasetninja.com/uavdt). The processed inputs here are intended for research. Obtain the original data from the providers if you wish to verify preprocessing. No video frames, raw annotation files, or third-party evaluation toolkits are bundled.

The original importer checks frame identities from file names. It derives a perception proxy from annotation geometry and motion. It does not train or run a detector on image pixels. The radio channels, edge load, and six observer views are simulated. The simulator uses window averages from the offline traces. Deploying it online would require estimates of those quantities.

Expected input layout under the UAVDT directory, with M0101 as an example:

~~~text
M_attr/train/M0101_attr.txt
UAV-benchmark-M/M0101/img000001.jpg
UAV-benchmark-MOTD_v1.0/GT/M0101_gt_whole.txt
~~~

~~~sh
python prepare_inputs.py --dataset-root /path/to/UAVDT
python scripts/run_statistical_experiment.py --project-root . --config configs/experiment.yaml --dataset-root /path/to/UAVDT --out-dir build/full --seeds 0:30 --workers 4
python scripts/analyze_statistical_experiment.py --results-dir build/full
python scripts/plot_combined.py --results-dir build/full
~~~

`prepare_inputs.py` checks the annotation and attribute files against [the archived hashes](results/protocol.json), verifies all frame identities, and compares the newly derived inputs with the supplied features. The second command runs the original import and simulation path. Choose a new output directory for another run.

The archive stores a 94 × 180 × 6 array in `inputs` and its field names in `columns`. The fields are bounding-box area fraction, normalized distance to the image center, normalized speed, absolute change in speed, normalized occlusion, and the out-of-view indicator. The simulation uses a 1080 × 540 coordinate frame. Load the file with `numpy.load("data/inputs.npz", allow_pickle=False)`.

For each mission and seed, all schemes start with the same channel and load traces and observer biases. The sequence of subsequent random draws depends on their actions. Details of the simulation and the mission success criterion are in [src/simulator.py](src/simulator.py).
