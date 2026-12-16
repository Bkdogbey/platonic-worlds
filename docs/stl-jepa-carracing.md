# STL-JEPA · CarRacing recovery

## First coding task

Implement a small, testable reference scorer for recovery from lateral deviation. Keep existing experiments and their defaults intact. Start with the scorer and unit tests, then connect it to episode data in a separate change. No model training is needed for this task.

### Inputs and timing

Use the signed lateral offset `e_y` defined in `src/env/road_geometry.py`. The provisional center band is ±1.5 simulator units. The margin is `band - abs(e_y)`. A zero margin counts as inside.

Anchor at the first outside sample after an inside sample. The two context images end at the anchor. Action t moves the simulator from sample t to t+1. The scorer takes only the H future samples, in chronological order.

### Requirement

Find a run of six consecutive in-band observations within the next 30 steps. With the pilot's 50 Hz physics and frame skip of 3, the six observations span five intervals or 0.30 seconds. These settings are provisional.

For each valid start, take the smallest margin over the run. The largest of those minima is the exact STL robustness. For H=30, valid starts are steps 1 through 25 inclusive. Reject incomplete horizons. Report first entry, first qualifying start, robustness and outcome. The earliest qualifying start can differ from the best-scoring start.

### Checks

- Cover immediate recovery, final possible start, interrupted entry, no entry, exact zero, and a short trace.
- Compare against the original six exploratory tracks with seeds 31000–31005 if available. Drop the first 20 frames, require two valid context images and retain the same 56 exits with 40 future steps for all horizons.
- The expected counts below come from the pilot. Nearby exits overlap. Keep these tracks separate from the eventual test set.

| Future steps | Sustained | Entered only | No entry |
| ---: | ---: | ---: | ---: |
| 8 | 1 | 7 | 48 |
| 20 | 17 | 5 | 34 |
| 30 | 24 | 10 | 22 |
| 40 | 31 | 10 | 15 |

For seed 31000 at frame 174, first re-entry is step 21 and the first full dwell ends at step 26. The 30-step score is approximately 0.42569229.

## Research question for later work

Does matching the robustness of imagined and realized trajectories improve recovery prediction beyond pointwise margin supervision? Hold the architecture and data fixed when comparing Margin-JEPA with STL-JEPA. This audit only defines labels. It does not establish any model performance.
