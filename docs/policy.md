# Multi-UAV decision rules

[Overview and reproduction commands](../README.md) · [Policy implementation](../src/policies.py) · [Simulator](../src/simulator.py) · [Experiment settings](../configs/experiment.yaml)

The deterministic policy `ClosedLoopTaskOrientedOrchestration.act` chooses one configuration per 1 s window. The execution loop advances every 100 ms. A mission can change stage within a window. The next policy call uses the stage reached by that time.

## Bandwidth and roles

For UAV *i*, let *cᵢ* denote its window-mean spectral efficiency in bit/s/Hz and *vᵢ* its mean view quality. The channel score is `qᵢ = clip((cᵢ − 1) / 5, 0, 1)`. View quality combines target size, distance to the image center, occlusion, visibility, motion, and observer biases. See `_base_visibility` and `_window_view_quality` in the simulator.

| Stage | Score uᵢ |
| --- | --- |
| Search | 0.50 qᵢ + 0.50 vᵢ |
| Confirmation | 0.35 qᵢ + 0.65 vᵢ |
| Tracking | 0.30 qᵢ + 0.70 vᵢ |

Multiply the score of the UAV selected at the last sampled frame by 1.12 and place that UAV first, when present. Rank the others by descending score. Ranks 1 and 2 are trackers, 3 and 4 are searchers, and 5 and 6 provide support. The active subset consists of the first *k* UAVs.

For each UAV, compute `wᵢ = bᵢ (0.01 + gᵢ uᵢ)`. The role multiplier *bᵢ* is 1.35 for trackers, 1.00 for searchers, and 1.10 for support. The gain triples below give *gᵢ* for the first UAV, the second UAV, and each remaining UAV, in that order. Allocate `20 × wᵢ / sum(w)` MHz. All six weights enter the normalization. Only active UAVs execute sensing and inference for the current sample.

## Sensing and offloading

Let **C** denote the average of the six unnormalized spectral efficiencies and **L** the window-mean normalized edge load. **m** counts consecutive tracking misses, **s** is the mean of the last ten per-frame success indicators available, and **n** counts valid tracking frames. Detection counts as the first confirmation hit.

Occlusion **O** is the window mean of the annotation clipped to [0, 2] and divided by 2. Speed is the displacement of the target center per frame divided by the image diagonal. Let **J** be the window mean of the absolute change in that speed. The variable named `jerk` in the code refers to this quantity. The tracking risk is

~~~text
r = max(clip(m / 8, 0, 1), 0.70 × O, 0.45 × clip(25 × J, 0, 1))
~~~

Read the tracking rows from top to bottom and use the **first matching row**. The policy sets the rate, active count, gains, and offloading request together.

| Stage and condition | Requested Hz | Active UAVs | Gains | Select first UAV for offloading when |
| --- | ---: | ---: | --- | --- |
| Search | 3 if C > 2.5, else 2.5 | 3 until 70% of search time elapses, then 4 | (3.5, 1.5, 0.05) | C > 3 and L < 0.72 |
| Confirmation | 3 with a hit, else 3.5 | 3 | (3.5, 1.5, 0.05) | L < 0.72 |
| Tracking with m > 0 or r ≥ 0.50 | 3.5 | 4 | (3, 1.5, 0.05) | L < 0.72 |
| Tracking with s ≥ 0.98, r < 0.05 and n ≥ 30 | 2 | 2 | (4, 1, 0) | Never |
| Tracking with s ≥ 0.95 and r < 0.10 | 2.5 | 2 | (3.5, 1.2, 0.02) | C ≥ 3 |
| Tracking with r < 0.30 | 3 | 3 | (3.2, 1.4, 0.04) | L < 0.72 |
| Remaining tracking cases | 3.2 | 3 | (3, 1.5, 0.05) | L < 0.72 |

The simulator multiplies the requested rate by window duration and rounds to the nearest integer, breaking ties toward the even integer. It clips the count to the available frame positions, with a minimum of one. It places the samples using integer indices from `numpy.linspace` between the first and last frame in the window.

| Requested rate in a full 1 s window | 2 Hz | 2.5 Hz | 3 Hz | 3.2 Hz | 3.5 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scheduled samples | 2 | 2 | 3 | 3 | 4 |

The requested offloading ratio is the number of selected UAVs divided by **six**, including inactive UAVs. It is 1/6 if the last-column condition holds and 0 otherwise. If transmission, queuing, and inference together exceed 250 ms, the selected UAV executes the heavy model locally. The realized offloading frequency can therefore differ from the requested ratio. Other active UAVs run the lightweight onboard model.

## Worked example

Suppose a tracking update reports one consecutive miss and L = 0.60. The first tracking row applies regardless of the exact occlusion value. The four highest-ranked UAVs are active. A 3.5 Hz request produces four samples in this window. The bandwidth gains are (3, 1.5, 0.05). Only the first UAV requests offloading. If L instead reaches 0.72, all inference stays local and the sensing decision is unchanged.

This also illustrates the state selection guideline in Section IV.A. The precise occlusion value is unnecessary for that sensing decision, whereas an uncertain load near 0.72 could change the offloading decision. The archived runs use complete simulated observations. They do not evaluate a missing-data estimator.

## Mission criteria and baselines

The search window is 130 frames. A detection requires confidence of at least 0.48 within that window. The detection counts as one hit. A subsequent hit at confidence 0.50 or above confirms the target. The confirmation cutoff in the simulator is the search deadline plus eight frames. During tracking, confidence of at least 0.40 gives a direct observation. Propagation can maintain the track between observations. The mission must accumulate 50 valid tracking frames after confirmation. Each input trace spans at most 180 frames.

The fixed baseline uses equal bandwidth, a 4 Hz request, a nominal offloading ratio of 0.35, and six active UAVs. The link-aware baseline uses channel-based bandwidth and adapts sensing and offloading to the network state with five active UAVs. The single-domain baseline uses four active UAVs and adapts only the sensing rate to stage and tracking misses. See the three policy classes in [policies.py](../src/policies.py) for all branches.
