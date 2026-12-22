"""Task 11: directly supervise center margins on successive pairs of real frames."""

import json
import logging
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from dataset.torch_dataset import recovery_config
from dataset.trials import (
    OFFSET,
    check_trial_keys,
    find_trials,
    load_offsets,
    load_trial_windows,
    read_saved_trials,
)
from env.collect import collect_episode, make_environment, recovery_run_args
from evaluate.image_diagnostic import summarize_images
from evaluate.readout_matrix import file_digest, head_target, weights_digest
from models.constraint_encoder import ResidualEncoder
from models.conv_jepa import ConvEncoder
from models.readout import Readout

logger = logging.getLogger(__name__)


def frame_pairs(frames: torch.Tensor) -> torch.Tensor:
    """From exit through the last future frame, pair (t-1,t) for each target t."""
    if frames.ndim != 4 or frames.shape[1] < 2:
        raise ValueError("Expected [trials, steps including exit, height, width]")
    return frames.unfold(1, 2, 1).movedim(-1, 2).flatten(0, 1)


def margin_targets(offset: torch.Tensor, config: dict) -> torch.Tensor:
    return head_target(offset, "margin", config)


def image_model(config: dict, arch: str) -> nn.Module:
    """Train both trunks from scratch with the same normalization and scalar head."""
    dim = config["conv_jepa_dim"]
    size = config["dataset"]["image_size"]
    if arch == "small":
        encoder = ConvEncoder(2, dim, size)
    elif arch == "resnet":
        encoder = ResidualEncoder(2, dim, size, config["image_diagnostic"]["pool"])
    else:
        raise ValueError(f"Unknown image encoder {arch}")
    return nn.Sequential(
        encoder, nn.LayerNorm(dim, elementwise_affine=False), Readout(dim, config["readout"]["hidden"])
    )


def fit_images(config, arch, frames, margins, device):
    settings = config["image_diagnostic"]
    seed = config["random_state"]
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = image_model(config, arch).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    x, y = frame_pairs(frames), margins.flatten()
    if margins.shape != (len(frames), frames.size(1) - 1) or not torch.isfinite(y).all():
        raise ValueError("Missing or misaligned margin targets")
    use_bf16 = device.type == "cpu" and settings["cpu_bfloat16"]
    history = []
    for epoch in range(settings["epochs"]):
        total = 0.0
        batches = torch.randperm(len(y), generator=order).split(settings["batch_size"])
        for step, idx in enumerate(batches):
            inputs = x[idx].to(device, memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                prediction = model(inputs)
            loss = nn.functional.l1_loss(prediction.float(), y[idx].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite image loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
            if step % settings["log_every"] == 0:
                logger.info("%s epoch %d batch %d/%d MAE %.4f", arch, epoch + 1, step, len(batches), loss.item())
        history.append(total / len(y))
    return model.eval(), history


@torch.no_grad()
def predict_images(model, frames, settings, device):
    batches = frame_pairs(frames).split(settings["batch_size"])
    outputs = [model(x.to(device, memory_format=torch.channels_last)).cpu() for x in batches]
    return torch.cat(outputs).view(len(frames), -1)


def track_examples(config, trials, path):
    """Check the physical labels before pairing each future offset with its two frames."""
    expected = [{"exit_step": t["exit_step"], "outcome": t["outcome"]} for t in trials]
    if find_trials(load_offsets(str(path)), config["task"]) != expected:
        raise ValueError(f"Recorded exits or outcomes differ for {path}")
    windows = load_trial_windows([{**t, "path": str(path)} for t in trials], recovery_config(config))
    return windows["images"][:, 1:, 0], windows["states"][:, 2:, OFFSET]


def replay_examples(config, trials):
    """Regenerate only the specified train or validation drive in a temporary directory."""
    first = trials[0]
    args = recovery_run_args(config, first["run"])
    episode = first["seed"] - args.seed
    with TemporaryDirectory() as directory:
        env = make_environment(args)
        try:
            collect_episode(env, args, episode, Path(directory))
        finally:
            env.close()
        return track_examples(config, trials, Path(directory) / Path(first["path"]).name)


def image_examples(config, trials):
    if config["conv_jepa_frames"] != 2:
        raise ValueError("Task 11 compares two-frame stacks")
    parts = []
    for path, group in groupby(trials, key=lambda t: t["path"]):
        batch = list(group)
        if config["image_diagnostic"]["replay"]:
            parts.append(replay_examples(config, batch))
        else:
            parts.append(track_examples(config, batch, path))
    images, offsets = zip(*parts)
    return torch.cat(images), torch.cat(offsets)


def report_images(config, trials, train_offset, val_offset, predictions, fits, device):
    settings = config["image_diagnostic"]
    report = summarize_images(config, trials, train_offset, val_offset, predictions)
    report["fits"] = fits
    report["settings"] = settings
    report["seed"] = config["random_state"]
    report["tracks"] = {name: len({(t["run"], t["seed"]) for t in rows}) for name, rows in trials.items()}
    report["frame_pairs"] = {"train": train_offset.numel(), "val": val_offset.numel()}
    report["task8_files_sha256"] = {
        key: file_digest(config["readout_matrix"][key]) for key in ("results_file", "trials_file")
    }
    report["device"] = str(device)
    report["torch"] = str(torch.__version__)
    report["trials"] = {name: len(rows) for name, rows in trials.items()}
    report["trials_sha256"] = file_digest(config["recovery_data"]["trials_file"])
    report["center"] = config["task"]["center"]
    report["target_clip"] = config["readout"]["target_clip"]
    report["deadline"] = config["readout_matrix"]["deadline"]
    report["hold"] = config["task"]["stay"]
    return report


def run_image_diagnostic(config):
    """One fixed fit per architecture. Evaluate on validation only after training."""
    settings = config["image_diagnostic"]
    output = Path(settings["results_file"])
    if output.exists():
        raise FileExistsError(output)
    trials = read_saved_trials(config, ["train", "val"])
    check_trial_keys(trials)
    directory = Path(settings["checkpoint_dir"])
    directory.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames, offsets = image_examples(config, trials["train"])
    target = margin_targets(offsets, config)
    fits = {}
    for arch in settings["architectures"]:
        model, history = fit_images(config, arch, frames, target, device)
        with (directory / f"{arch}.pt").open("xb") as checkpoint:
            torch.save(model.state_dict(), checkpoint)
        fits[arch] = {"training_mae": history, "weights_sha256": weights_digest(model)}
    del frames
    val, val_offset = image_examples(config, trials["val"])
    predictions = {}
    for arch in fits:
        model = image_model(config, arch)
        state = torch.load(directory / f"{arch}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if weights_digest(model) != fits[arch]["weights_sha256"]:
            raise ValueError(f"Changed weights for {arch}")
        model.to(device, memory_format=torch.channels_last).eval()
        predictions[arch] = predict_images(model, val, settings, device)
    save_image_results(config, trials, offsets, val_offset, predictions, fits, device)


def save_image_results(config, trials, train_offset, val_offset, predictions, fits, device):
    report = report_images(config, trials, train_offset, val_offset, predictions, fits, device)
    settings = config["image_diagnostic"]
    with (Path(settings["checkpoint_dir"]) / "val_predictions.pt").open("xb") as cache:
        torch.save({"trials": trials["val"], "offset": val_offset, "predictions": predictions}, cache)
    output = Path(settings["results_file"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as results:
        json.dump(report, results, indent=2, allow_nan=False)
        results.write("\n")
