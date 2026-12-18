"""Task 6: score every trial from true positions (A), the real future (B) and the imagined future (C)."""

import torch
import torch.nn.functional as F

from dataset.trials import OFFSET
from models.readout import Readout
from stl.score import deciding_step, settle_score
from trainers.conv_jepa import ConvJEPA


def read_offsets(
    model: ConvJEPA, readout: Readout, windows: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True e_y over each trial's future, and the readout's e_y on the real (B) and imagined (C) future.

    Each is [trials, horizon]; step j is the frame j steps after the exit.
    """
    batch = {key: value.to(device) for key, value in windows.items()}
    with torch.no_grad():
        context, futures, taken, _ = model.split_batch(batch)
        real = model.encode_targets(futures)  # teacher embeddings of the real future, as in task 5
        imagined = model.rollout(F.layer_norm(model.encoder(context), (model.dim,)), taken)
        b = readout(real.flatten(0, 1)).view(real.shape[:2])
        c = readout(imagined.flatten(0, 1)).view(imagined.shape[:2])
    true = batch["states"][:, model.ctx :, OFFSET]
    return true.cpu(), b.cpu(), c.cpu()


def score_trials(true: torch.Tensor, b: torch.Tensor, c: torch.Tensor, config: dict) -> dict[str, torch.Tensor]:
    """Per trial: scores A, B and C, the distance errors of B and C, and C's error at the step that decides A.

    Errors compare distances with the true distance capped at readout.target_clip, the cap the readout learned.
    """
    task = config["task"]
    distance = true.abs()
    capped = distance.clamp(max=config["readout"]["target_clip"])
    error_b, error_c = (b.abs() - capped).abs(), (c.abs() - capped).abs()
    step = deciding_step(distance, task["center"], task["stay"])
    return {
        "score_a": settle_score(distance, task["center"], task["stay"]),
        "score_b": settle_score(b.abs(), task["center"], task["stay"]),
        "score_c": settle_score(c.abs(), task["center"], task["stay"]),
        "error_b": error_b.mean(dim=1),
        "error_c": error_c.mean(dim=1),
        "deciding_step": step,
        "error_c_at_deciding": error_c.gather(1, step[:, None]).squeeze(1),
    }
