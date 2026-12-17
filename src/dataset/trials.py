"""Find the recovery trials on recorded tracks and count their outcomes."""

from __future__ import annotations

from collections import Counter

import torch
import webdataset as wds

from dataset.torch_dataset import skip_png
from env.road_geometry import STATE_NAMES
from stl.recovery import OUTCOMES, find_exits, future_distance, outcome, select_trials

OFFSET = STATE_NAMES.index("e_y")


def load_offsets(path: str) -> torch.Tensor:
    """Signed distance from the road center at every recorded step of one track; images are not decoded."""
    samples = list(wds.WebDataset(path, shardshuffle=False).decode(skip_png, "rgb8"))
    steps = [int(sample["__key__"]) for sample in samples]
    if steps != list(range(len(samples))):
        raise ValueError(f"{path}: recorded steps are not 0, 1, 2, ... in order")
    offsets = torch.tensor([float(sample["state.npy"][OFFSET]) for sample in samples])
    if torch.isnan(offsets).any():
        raise ValueError(f"{path}: e_y has missing values")
    return offsets


def find_trials(offsets: torch.Tensor, task: dict) -> list[dict]:
    """Exit step and outcome of every trial on one track, without overlapping futures."""
    trials = []
    for step in select_trials(find_exits(offsets, task), task):
        label = outcome(future_distance(offsets, step, task), task)
        trials.append({"exit_step": step, "outcome": label})
    return trials


def list_trials(episodes: list[dict], task: dict) -> list[dict]:
    """The trials on every given track, each tagged with its run, seed and file."""
    trials = []
    for episode in episodes:
        for trial in find_trials(load_offsets(episode["path"]), task):
            source = {key: episode[key] for key in ("run", "seed", "path")}
            trials.append({**source, **trial})
    return trials


def count_outcomes(trials: list[dict]) -> dict[str, dict]:
    """Per run: the number of trials, and the count and share of each outcome."""
    counts = {}
    for run in sorted({trial["run"] for trial in trials}):
        found = Counter(trial["outcome"] for trial in trials if trial["run"] == run)
        total = sum(found.values())
        counts[run] = {
            "trials": total,
            "count": {name: found[name] for name in OUTCOMES},
            "share": {name: found[name] / total for name in OUTCOMES},
        }
    return counts
