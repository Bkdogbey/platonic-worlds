import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.trials import OFFSET
from trainers.conv_jepa import ConvJEPA, world_model_config


def frame_stack_config(config: dict) -> dict:
    """The config with recovery windows as long as the encoder's input, so each window is one frame stack."""
    data = {**config["recovery_data"], "window_length": config["conv_jepa_frames"]}
    return {**config, "recovery_data": data}


def load_world_model(config: dict) -> ConvJEPA:
    """The task 4 world model with its saved weights, frozen."""
    cfg = world_model_config(config)
    model = ConvJEPA(cfg)
    # weights_only=False: a Lightning checkpoint also stores callback and loop state; the file is our own
    checkpoint = torch.load(cfg["conv_jepa_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval().requires_grad_(False)


def embed_windows(
    model: ConvJEPA, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher embeddings of every frame stack in loader, normalised as in task 4, and e_y at each stack's last frame."""
    embeddings, offsets = [], []
    with torch.no_grad():
        for batch in loader:
            frames = batch["images"].squeeze(2).to(device)  # [B, ctx, S, S]
            z = F.layer_norm(model.target(frames), (model.dim,))
            embeddings.append(z.cpu())
            offsets.append(batch["states"][:, -1, OFFSET])
    return torch.cat(embeddings), torch.cat(offsets)
