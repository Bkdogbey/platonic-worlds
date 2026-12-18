"""Score one task on a batch of drives: get to the road center and stay there."""

import torch


def deciding_step(distance: torch.Tensor, center: float, stay: int) -> torch.Tensor:
    """Return, per drive, the step the score comes from: the worst moment of the best stretch.

    distance: (drives, steps), how far the car is from the road center.
    """
    margin = center - distance  # positive while the car is centered
    stretches = margin.unfold(1, stay + 1, 1)  # every stretch that is long enough
    worst = stretches.min(dim=-1)  # a stretch is as good as its worst moment
    best = worst.values.argmax(dim=1)  # the drive is as good as its best stretch
    return best + worst.indices.gather(1, best[:, None]).squeeze(1)


def settle_score(distance: torch.Tensor, center: float, stay: int) -> torch.Tensor:
    """Return one score per drive; positive means the car settled.

    distance: (drives, steps), how far the car is from the road center.
    Only the deciding step gets a gradient.
    """
    step = deciding_step(distance, center, stay)
    return (center - distance).gather(1, step[:, None]).squeeze(1)
