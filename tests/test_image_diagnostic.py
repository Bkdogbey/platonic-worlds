import json

import pytest
import torch

from evaluate.image_diagnostic import archived_errors, image_metrics, mode_medians
from trainers.image_diagnostic import frame_pairs, image_model, margin_targets, run_image_diagnostic
from utils import load_config


def test_pairs_end_at_the_target_and_never_cross_trial_boundaries():
    frames = torch.tensor([[0, 1, 2], [10, 11, 12]])[:, :, None, None]
    assert frame_pairs(frames).flatten(1).tolist() == [[0, 1], [1, 2], [10, 11], [11, 12]]


def test_target_clips_both_sides_of_road_and_keeps_boundary_at_zero():
    config = load_config("configs")
    values = torch.tensor([-20.0, -2.0, 0.0, 2.0, 20.0])
    torch.testing.assert_close(margin_targets(values, config), torch.tensor([-4.67, 0.0, 2.0, 0.0, -4.67]))


def test_mode_medians_use_training_labels_only():
    trials = {
        "train": [{"run": "a"}, {"run": "a"}, {"run": "b"}],
        "val": [{"run": "b"}, {"run": "a"}],
    }
    medians, guess = mode_medians(trials, torch.tensor([-1.0, 3.0, 2.0]))
    assert medians == {"a": 1.0, "b": 2.0}
    assert guess.tolist() == [2.0, 1.0]


def test_score_sign_and_step_sign_have_separate_denominators():
    config = load_config("configs")
    target = torch.full((2, 30), -1.0)
    target[0, -9:] = 0.0
    prediction = target.clone()
    prediction[0, -1] = -0.1
    result = image_metrics(prediction, target, config)
    assert result["boundary_steps"] == 9
    assert result["sign_accuracy"] == pytest.approx(59 / 60)
    assert result["boundary_sign_accuracy"] == pytest.approx(8 / 9)
    assert result["missed_recoveries"] == 1
    assert result["false_successes"] == 0
    assert result["robustness_mae"] == pytest.approx(0.05)


@pytest.mark.parametrize("arch", ["small", "resnet"])
def test_each_architecture_maps_two_images_to_one_scalar(arch):
    config = load_config("configs")
    model = image_model(config, arch)
    assert model(torch.zeros(2, 2, 84, 84)).shape == (2,)


def test_archived_reference_refuses_shifted_trials(tmp_path):
    file = tmp_path / "trials.json"
    row = {"run": "normal", "seed": 1, "exit_step": 26, "true": 0.5}
    file.write_text(json.dumps({"matrix": {}, "noise0.0_seed42": {"margin": [row]}}))
    config = load_config("configs")
    config["readout_matrix"].update(trials_file=str(file), results_file=str(file), repeat_seeds=[])
    truth = torch.tensor([0.5])
    with pytest.raises(ValueError, match="Task 8 keys"):
        archived_errors(config, [{**row, "exit_step": 27}], truth, truth)


def test_results_are_never_replaced(tmp_path):
    file = tmp_path / "results.json"
    file.write_text("previous")
    config = load_config("configs")
    config["image_diagnostic"]["results_file"] = str(file)
    with pytest.raises(FileExistsError):
        run_image_diagnostic(config)
    assert file.read_text() == "previous"


def test_end_to_end_keeps_saved_results_and_uses_only_train_and_val(tmp_path, monkeypatch):
    config = load_config("configs")
    output = tmp_path / "report.json"
    directory = tmp_path / "fits"
    config["image_diagnostic"].update(
        architectures=["small"],
        epochs=1,
        checkpoint_dir=str(directory),
        results_file=str(output),
        cpu_bfloat16=False,
    )
    config["task"].update(window=2, stay=0)
    config["readout_matrix"].update(deadline=2, repeat_seeds=[], bootstrap={"resamples": 5, "level": 0.95})
    trials = {
        name: [{"run": "normal", "seed": seed, "exit_step": 21} for seed in seeds]
        for name, seeds in [("train", [1, 2]), ("val", [3, 4])]
    }
    path = tmp_path / "trials.json"
    path.write_text(json.dumps(trials))
    config["recovery_data"]["trials_file"] = str(path)
    # Tiny archived validation fixture, one successful and one failed recovery.
    saved = {"matrix": {}}
    for noise in (0.0, 0.3):
        key = f"noise{noise}_seed42"
        row = {"fit_recorded_eval_recorded": 0.0, "fit_recorded_eval_imagined": 0.0}
        saved[key] = {"margin": [{**t, **row, "true": v} for t, v in zip(trials["val"], [1.0, -1.0])]}
        cells = {name: {"margin_error": {"capped_by_horizon": [1.0, 1.0]}} for name in row}
        saved["matrix"][key] = {"margin": {"cells": cells}}
    archive = tmp_path / "archive.json"
    archive.write_text(json.dumps(saved))
    config["readout_matrix"].update(trials_file=str(archive), results_file=str(archive))
    seen = []

    def examples(config, rows):
        seen.append(rows)
        return torch.zeros(2, 3, 84, 84), torch.tensor([[1.0, 1.0], [3.0, 3.0]])

    monkeypatch.setattr("trainers.image_diagnostic.image_examples", examples)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    run_image_diagnostic(config)
    assert seen == [trials["train"], trials["val"]]
    report = json.loads(output.read_text())
    assert report["validation"]["small"]["trials"] == 2
    assert report["references"]["train_median"]["robustness_mae"] == 1.0
    assert (directory / "small.pt").is_file()
    assert (directory / "val_predictions.pt").is_file()
