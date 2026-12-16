"""Score one task on a batch of drives: get to the road center and stay there."""

import torch


def settle_score(distance: torch.Tensor, center: float, stay: int) -> torch.Tensor:
    """Return one score per drive; positive means the car settled.

    distance: (drives, steps), how far the car is from the road center.
    """
    margin = center - distance  # positive while the car is centered
    stretches = margin.unfold(1, stay + 1, 1)  # every stretch that is long enough
    worst_moment = stretches.min(
        dim=-1
    ).values  # a stretch is as good as its worst moment
    return worst_moment.max(dim=1).values  # the drive is as good as its best stretch
