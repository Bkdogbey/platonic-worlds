"""Compare real-image margin predictors with the archived Task 8 readouts."""

import json
from pathlib import Path

import torch

from evaluate.readout_matrix import (
    condition_name,
    head_target,
    margin_score,
    paired_interval,
    score_metrics,
    track_resamples,
)


def mode_medians(trials, train_scores):
    """Fit on training trials only. Driving mode is privileged metadata."""
    medians = {}
    for mode in sorted({trial["run"] for trial in trials["train"]}):
        indices = [i for i, trial in enumerate(trials["train"]) if trial["run"] == mode]
        medians[mode] = train_scores[indices].quantile(0.5).item()
    return medians, torch.tensor([medians[trial["run"]] for trial in trials["val"]])


def image_metrics(prediction, target, config):
    """Errors in physical units. The target alone is capped, as in Task 8."""
    if prediction.shape != target.shape or not torch.isfinite(prediction).all():
        raise ValueError("Invalid image predictions")
    error = (prediction - target).abs()
    near = target.abs() <= config["image_diagnostic"]["boundary_band"]
    correct = (prediction >= 0) == (target >= 0)
    score = margin_score(prediction, config)
    return {
        "margin_mae": error.mean().item(),
        "sign_accuracy": correct.float().mean().item(),
        "boundary_steps": int(near.sum()),
        "boundary_mae": error[near].mean().item() if near.any() else None,
        "boundary_sign_accuracy": correct[near].float().mean().item() if near.any() else None,
        **score_metrics(margin_score(target, config), score),
    }


def archived_errors(config, val, raw_scores, scores):
    """Pair precomputed validation scores by trial. Average absolute errors over readout seeds."""
    settings = config["readout_matrix"]
    saved = json.loads(Path(settings["trials_file"]).read_text())
    matrix = json.loads(Path(settings["results_file"]).read_text())["matrix"]
    seeds = [config["random_state"], *settings["repeat_seeds"]]
    keys = [(trial["run"], trial["seed"], trial["exit_step"]) for trial in val]
    summaries, errors = {}, {}
    for noise in [settings["ablation_noise"], config["readout"]["input_noise"]]:
        names = [condition_name(noise, seed) for seed in seeds]
        rows = [saved[name]["margin"] for name in names]
        for entries in rows:
            found = [(row["run"], row["seed"], row["exit_step"]) for row in entries]
            truth = torch.tensor([row["true"] for row in entries])
            if found != keys or not torch.equal(truth, raw_scores):
                raise ValueError("Task 8 keys or physical robustness differ from the current validation trials")
        for source in ["recorded", "imagined"]:
            cell = f"fit_recorded_eval_{source}"
            label = f"{source}_noise{noise}"
            prediction = torch.tensor([[row[cell] for row in entries] for entries in rows])
            errors[label] = (prediction - scores).abs().mean(dim=0)
            per_step = [
                matrix[name]["margin"]["cells"][cell]["margin_error"]["capped_by_horizon"] for name in names
            ]
            summaries[label] = {
                "seeds": seeds,
                "margin_mae": torch.tensor(per_step).mean().item(),
                "robustness_mae": errors[label].mean().item(),
            }
    return summaries, errors


def summarize_images(config, trials, train_offset, val_offset, predictions):
    target = head_target(val_offset, "margin", config)
    scores = margin_score(target, config)
    raw = margin_score(config["task"]["center"] - val_offset.abs(), config)
    references, errors = archived_errors(config, trials["val"], raw, scores)
    train_scores = margin_score(head_target(train_offset, "margin", config), config)
    medians, guess = mode_medians(trials, train_scores)
    errors["mode_median"] = (scores - guess).abs()
    references["mode_median"] = {"train_medians": medians, **score_metrics(scores, guess)}
    constant = train_scores.quantile(0.5).expand_as(scores)
    errors["train_median"] = (scores - constant).abs()
    references["train_median"] = {"median": constant[0].item(), **score_metrics(scores, constant)}
    metrics = {}
    for arch, prediction in predictions.items():
        metrics[arch] = image_metrics(prediction, target, config)
        errors[arch] = (margin_score(prediction, config) - scores).abs()

    bootstrap = config["readout_matrix"]["bootstrap"]
    samples = track_resamples(trials["val"], bootstrap["resamples"], config["random_state"])

    def interval(delta):
        return paired_interval(lambda idx: delta[idx].mean().item(), len(scores), samples, bootstrap["level"])

    diffs = {}
    if {"small", "resnet"} <= predictions.keys():
        small = (predictions["small"] - target).abs()
        residual = (predictions["resnet"] - target).abs()
        diffs["margin_mae_resnet_minus_small"] = interval((residual - small).mean(dim=1))
        diffs["score_mae_resnet_minus_small"] = interval(errors["resnet"] - errors["small"])
    ref = f"recorded_noise{config['readout_matrix']['ablation_noise']}"
    for arch in predictions:
        diffs[f"score_mae_{arch}_minus_{ref}"] = interval(errors[arch] - errors[ref])
    for name in errors:
        if name.startswith("imagined_"):
            for baseline in ["mode_median", "train_median"]:
                diffs[f"score_mae_{name}_minus_{baseline}"] = interval(errors[name] - errors[baseline])
    return {"validation": metrics, "references": references, "paired_differences": diffs, "bootstrap": bootstrap}
