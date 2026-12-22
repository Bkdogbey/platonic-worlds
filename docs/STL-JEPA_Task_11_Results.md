# Task 11 · Can two CarRacing frames reveal the center margin?

**Yes, on the replayed validation tracks.** Both directly supervised networks recovered the margin accurately. Even the same small convolutional architecture used in JEPA got 167 of 172 recovery verdicts right when it saw the real future frames.

This is a perception diagnostic. A forecast has to predict those frames’ physical consequences using only the starting images and future actions.

## Results

The two new fits used 27,660 pairs from 922 training trials on 99 tracks. Evaluation used 5,160 pairs from 172 trials on 21 other tracks. Lower mean absolute error (MAE) is better. All rows use the same capped physical targets.

| Source | Per-step margin MAE | Recovery robustness MAE |
|---|---:|---:|
| Direct ConvEncoder on real frames | 0.110 | 0.095 |
| Direct ResidualEncoder on real frames | 0.080 | 0.076 |
| Frozen JEPA on recorded frames, noise-free readout | 0.964 | 0.742 |
| Frozen JEPA on recorded frames, readout noise 0.3 | 1.040 | 0.980 |
| JEPA rollout, same recorded-frame readout with noise 0.3 | 1.678 | 1.570 |
| JEPA rollout, noise-free recorded-frame readout | 6.882 | 6.915 |
| Training median by driving mode | — | 1.192 |
| Overall training median | — | 1.404 |

The per-mode median uses the training labels for each driving mode. The rollout error with noise 0.3 exceeded that reference by 0.378 (paired 95% interval 0.220 to 0.519). Against the overall median, the gap was 0.166 (−0.009 to 0.330).

| Direct model | Correct margin sign | Correct sign within 0.5 of the boundary | Missed recoveries out of 97 | False successes out of 75 |
|---|---:|---:|---:|---:|
| ConvEncoder | 97.4% | 88.6% | 2 | 3 |
| ResidualEncoder | 98.1% | 91.5% | 3 | 2 |

There were 1,137 near-boundary steps. The residual model lowered per-step MAE by 0.030 (paired 95% interval 0.025 to 0.035) and robustness MAE by 0.019 (0.009 to 0.029) relative to the small model. Both made five verdict errors.

## Implication for JEPA

The small architecture already reads position well with direct supervision. The large gap to the frozen JEPA readout warrants a controlled comparison of encoder training and readout fitting. Keep the same two frames, resolution, small encoder and 30-step horizon. Compare standard JEPA with JEPA that also learns margins from recorded frames. Measure recorded-frame decoding and action-conditioned rollout error separately before changing the temporal loss. This pilot did not train a new world model.

## What the numbers measure

Each example pairs two consecutive images with the margin at the second frame. The first pair ends one step after exit. A model never sees a later image when estimating that step. Driving mode is available only to the mode-median reference. A future-image model gets a new observation at every step, while a JEPA rollout has the two initial images and the action sequence.

- Both new encoders start from scratch. They share an affine-free layer normalization, a 512 → 128 → 1 readout, and per-step L1 supervision. The residual encoder keeps spatial layout by flattening its feature map.
- The target is `2 − min(|e_y|, 6.67)`. We cap the label only. Model outputs remain unclipped. The same reach-and-hold evaluator scores the best nine consecutive samples starting by step 22. No STL loss or JEPA prediction loss trains either image model.
- Both new fits use seed 42, two fixed epochs of 865 updates each, batches of 32, identical permutations, AdamW at 0.0003 and weight decay 0.0001. Training used CPU bfloat16 autocast and evaluation used float32.
- Task 8 references use the archived scores and per-step errors. Each reference averages errors over five readout seeds. Readout noise was used during fitting only. The original JEPA weights were unavailable for a fresh run.

## Data checks and scope

The original episode archives were unavailable. The pilot replayed the saved seeds using Gymnasium 1.3.0, Box2D 2.3.10 and pygame-ce 2.5.8. All 922 train and 172 validation exits and outcome labels matched the saved trials. All 172 raw validation robustness scores matched Task 8 exactly. No test drive was replayed or evaluated.

The pilot rendered the frames needed by the diagnostic and cached preprocessed inputs. On training seed 62038 these inputs and offsets matched a complete replay through the ordinary tar loader. Pixel identity with the original collection remains unverified. The results file includes input digests.

The intervals resample whole validation tracks within each driving mode 2,000 times. They describe uncertainty across tracks for these fits. The direct models have one training seed each. Differences against Task 8 also include changes in the training objective, optimization budget and possibly rendering. This pilot measures how well a supervised model can read these images. It cannot establish an upper bound on perception or show that changing the JEPA encoder will improve forecasting.

## Reproduction

1. Keep the other stages in [src/main.py](../src/main.py) on `skip`. Set only `image_diagnostic` to `run`.
2. Choose unused `results_file` and `checkpoint_dir` paths in [configs/config.yaml](../configs/config.yaml). The runner refuses to replace existing outputs.
3. For the original train and validation tars, leave `replay` false. For full seeded regeneration, set it true. Full regeneration uses more time than the pilot's selective rendering.
4. Run `python -u src/main.py` from the project root in the project environment. Return the block to `skip` afterward.

[Training](../src/trainers/image_diagnostic.py) · [Evaluation](../src/evaluate/image_diagnostic.py) · [Tests](../tests/test_image_diagnostic.py) · [Saved metrics](../results/stl_recovery/task11_images.json)
