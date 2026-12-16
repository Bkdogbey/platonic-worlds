"""Check exits and outcomes on tracks small enough to work out by hand."""

import pytest
import torch

from stl.recovery import find_exits, future_distance, outcome
from stl.score import settle_score

TASK = {"center": 2.0, "stay": 1, "window": 4, "skip_intro": 0}


@pytest.mark.parametrize(
    ("distance", "expected"),
    [
        ([1.0, 1.0, 5.0, 5.0], "settled"),  # back at once
        ([5.0, 5.0, 1.0, 1.0], "settled"),  # back at the last possible moment
        ([2.0, 2.0, 5.0, 5.0], "settled"),  # exactly on the line counts
        ([1.0, 5.0, 1.0, 5.0], "left again"),  # touches twice, never stays
        ([1.0, 5.0, 5.0, 1.0], "left again"),  # left once, then came back too late
        ([5.0, 5.0, 5.0, 1.0], "back too late"),
        ([5.0, 4.0, 3.0, 2.1], "never back"),
    ],
)
def test_outcomes(distance: list[float], expected: str) -> None:
    assert outcome(torch.tensor(distance), TASK) == expected


def test_exit_is_the_first_step_outside_on_either_side() -> None:
    track = torch.tensor([0.0, 1.0, -3.0, -4.0, -1.0, 0.0, 0.0, 3.0, 4.0])
    assert find_exits(track, TASK) == [2]  # the second exit has no full future
    assert future_distance(track, 2, TASK).tolist() == [4.0, 1.0, 0.0, 0.0]


def test_a_drive_shorter_than_the_stay_is_rejected() -> None:
    with pytest.raises(RuntimeError):
        settle_score(torch.tensor([[1.0]]), center=2.0, stay=1)
