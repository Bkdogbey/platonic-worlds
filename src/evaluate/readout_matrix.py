"""Task 8: read recovery from frozen recorded or imagined embeddings with per-step readouts."""

import hashlib
import json
from pathlib import Path

import torch

from dataset.torch_dataset import read_split, recovery_config
from dataset.trials import check_against_split, check_trial_keys, load_trial_windows, read_saved_trials
from evaluate.compare import embed_trials
from stl.score import reach_hold_score
from trainers.conv_jepa import ConvJEPA, world_model_config
from trainers.readout import load_readout, load_world_model
from utils import save_results


def embed_split(
    model: ConvJEPA, trials: list[dict], config: dict, device: torch.device
) -> dict[str, torch.Tensor]:
    """Recorded and imagined embeddings [trials, horizon, dim] and true e_y [trials, horizon], on the CPU.

    config is the recovery config; trials are decoded readout_matrix.chunk_trials at a time.
    """
    parts = {"recorded": [], "imagined": [], "offset": []}
    size = config["readout_matrix"]["chunk_trials"]
    for start in range(0, len(trials), size):
        windows = load_trial_windows(trials[start : start + size], config)
        for name, value in zip(parts, embed_trials(model, windows, device)):
            parts[name].append(value.cpu())
    return {name: torch.cat(values) for name, values in parts.items()}


def rollout_ignores_future(model: ConvJEPA, windows: dict[str, torch.Tensor], device: torch.device) -> bool:
    """True if the imagined embeddings stay identical when the future frames and all states are zeroed."""
    blanked = {**windows, "images": windows["images"].clone(), "states": torch.zeros_like(windows["states"])}
    blanked["images"][:, model.ctx :] = 0.0
    _, imagined, _ = embed_trials(model, windows, device)
    _, imagined_blanked, _ = embed_trials(model, blanked, device)
    return torch.equal(imagined, imagined_blanked)


def weights_digest(model: ConvJEPA) -> str:
    """SHA-256 over every parameter and buffer, to show that the frozen model did not change."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def file_digest(path: str) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_embeddings(config: dict, trials: dict[str, list[dict]]) -> dict:
    """Embed every trial of each split with the frozen task 4 model; save and return embeddings, trials and checks."""
    cfg = recovery_config(config)
    checkpoint = world_model_config(config)["conv_jepa_checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_world_model(config).to(device)
    before = weights_digest(model)
    first = next(iter(trials.values()))[: cfg["readout_matrix"]["chunk_trials"]]
    ignores_future = rollout_ignores_future(model, load_trial_windows(first, cfg), device)
    embedded = {name: embed_split(model, part, cfg, device) for name, part in trials.items()}
    checks = {
        "checkpoint": checkpoint,
        "checkpoint_sha256": file_digest(checkpoint),
        "weights_sha256": before,
        "weights_unchanged": weights_digest(model) == before,
        "eval_mode": not any(module.training for module in model.modules()),
        "no_gradients": not any(parameter.requires_grad for parameter in model.parameters()),
        "rollout_ignores_future": ignores_future,
    }
    path = Path(config["readout_matrix"]["embeddings_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {"trials": trials, "embeddings": embedded, "checks": checks}
    torch.save(cache, path)
    return cache


def margin_score(margin: torch.Tensor, config: dict) -> torch.Tensor:
    """Reach-and-hold robustness of margin traces [trials, horizon]: readout_matrix.deadline, hold task.stay."""
    return reach_hold_score(margin, config["readout_matrix"]["deadline"], config["task"]["stay"])


def verdict_counts(true: torch.Tensor, predicted: torch.Tensor) -> dict:
    """Settled (score >= 0) verdicts of predicted scores against true scores, and the balanced accuracy."""
    settled, called = true >= 0, predicted >= 0
    hit_rate = (called & settled).sum() / settled.sum()
    reject_rate = (~called & ~settled).sum() / (~settled).sum()
    return {
        "trials": len(true),
        "true_settled": int(settled.sum()),
        "predicted_settled": int(called.sum()),
        "missed_recoveries": int((settled & ~called).sum()),
        "false_successes": int((~settled & called).sum()),
        "balanced_accuracy": ((hit_rate + reject_rate) / 2).item(),
    }


def saved_task6_scores(config: dict, trials: list[dict], split: str) -> dict[str, torch.Tensor]:
    """Scores A, B and C saved by task 6 for split, in the order of trials, matched by (run, seed, exit_step)."""
    with Path(config["compare"]["trials_file"]).open() as rows_file:
        rows = json.load(rows_file)[split]
    by_key = {(row["run"], row["seed"], row["exit_step"]): row for row in rows}
    ordered = [by_key[(trial["run"], trial["seed"], trial["exit_step"])] for trial in trials]
    return {name: torch.tensor([row[name] for row in ordered]) for name in ("score_a", "score_b", "score_c")}


def historical_baseline(config: dict, cache: dict) -> dict:
    """The unchanged task 5 readout on the cached eval embeddings, checked trial by trial against task 6."""
    split = config["readout_matrix"]["eval_split"]
    embedded, center = cache["embeddings"][split], config["task"]["center"]
    readout = load_readout(config, embedded["recorded"].shape[-1])
    scores = {"score_a": margin_score(center - embedded["offset"].abs(), config)}
    with torch.no_grad():
        for name, source in (("score_b", "recorded"), ("score_c", "imagined")):
            offset = readout(embedded[source].flatten(0, 1)).view(embedded[source].shape[:2])
            scores[name] = margin_score(center - offset.abs(), config)
    saved = saved_task6_scores(config, cache["trials"][split], split)
    agreement = {
        name: {
            "max_abs_diff": (scores[name] - saved[name]).abs().max().item(),
            "verdict_flips": int(((scores[name] >= 0) != (saved[name] >= 0)).sum()),
        }
        for name in scores
    }
    verdicts = {source: verdict_counts(scores["score_a"], scores[name]) for name, source in (("score_b", "recorded"), ("score_c", "imagined"))}
    return {"agreement_with_task6": agreement, "verdicts": verdicts}


def check_readout_inputs(config: dict) -> dict:
    """Task 8 first checkpoint: check the trials, embed them with the frozen model, reproduce task 6; save it all."""
    settings = config["readout_matrix"]
    trials = read_saved_trials(config, [settings["fit_split"], settings["eval_split"]])
    check_trial_keys(trials)
    check_against_split(trials, read_split(config["recovery_data"]["split_file"]), config["task"])
    cache = extract_embeddings(config, trials)
    results = {
        "trials": {name: len(part) for name, part in trials.items()},
        "extraction": cache["checks"],
        "readout_checkpoint": config["readout"]["checkpoint"],
        "readout_checkpoint_sha256": file_digest(config["readout"]["checkpoint"]),
        "historical_baseline": historical_baseline(config, cache),
    }
    save_results(settings["results_file"], "checkpoint", results)
    return results
