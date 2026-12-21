from pathlib import Path
from types import SimpleNamespace

from dataset.torch_dataset import get_car_racing_dataloaders, make_recovery_split
from dataset.trials import cut_recovery_data, format_counts
from env.collect import collect_dataset, recovery_run_args
from evaluate.action_control import extract_rollout_inputs, run_action_control
from evaluate.compare import compare_scores
from evaluate.readout_matrix import check_readout_inputs, fit_readout_matrix, summarize_readout_matrix
from env.preview_episode import load_episode, play_episode
from trainers.conv_jepa import train_conv_jepa, train_world_model
from trainers.dynamics_trainer import format_results, run_dynamics_experiment, train_final_dynamics
from trainers.encoder_trainer import run_encoder_training
from trainers.invariance_eval import run_invariance_experiment
from trainers.joint_trainer import run_joint_experiment
from trainers.readout import train_readout
from trainers.temporal_gradient import check_temporal_gradient
from trainers.transfer_eval import format_adaptation, format_transfer, run_adaptation_experiment, run_transfer_experiment
from utils import load_config, skip_run

# The configuration: every YAML file in configs/ merged into one dict
config = load_config("configs")



with skip_run("skip", "collect_env_data") as check, check():
    # Options live in the `collect` block of configs/config.yaml
    collect_dataset(SimpleNamespace(**config["collect"]))


with skip_run("skip", "collect_recovery_data") as check, check():
    # Three runs for the recovery study; settings in `collect_recovery`
    for run in config["collect_recovery"]["runs"]:
        collect_dataset(recovery_run_args(config, run))


with skip_run("skip", "make_recovery_split") as check, check():
    # Run once: writes recovery_data.split_file and refuses to replace it
    make_recovery_split(config)


with skip_run("skip", "cut_recovery_data") as check, check():
    # Task 3 on the saved split: trials and outcomes per run, saved to results/stl_recovery
    summary = cut_recovery_data(config)
    print(format_counts(summary, config["recovery_data"]["min_timing_share"]))


with skip_run("skip", "train_world_model") as check, check():
    # Task 4: images and actions only, on the saved recovery split; val metrics go to world_model.results_file
    train_world_model(config)

with skip_run("skip", "fit_readout") as check, check():
    # Task 5: e_y from the frozen task 4 teacher's embedding of real frames; errors go to readout.results_file
    train_readout(config)

with skip_run("skip", "compare_scores") as check, check():
    # Task 6 on compare.split: scores A, B and C per trial and the summary go to the compare files
    compare_scores(config)

with skip_run("skip", "check_readout_inputs") as check, check():
    # Task 8, train and val only: trials, frozen embeddings and task 6 reproduced; saved to readout_matrix.results_file
    check_readout_inputs(config)

with skip_run("skip", "fit_readout_matrix") as check, check():
    # Task 8: heads fitted on train recorded or imagined embeddings, scored on val; saved to the readout_matrix files
    fit_readout_matrix(config)

with skip_run("skip", "summarize_readout_matrix") as check, check():
    # Task 8 summary over seeds from the saved matrix, no refitting; saved to readout_matrix.results_file
    summarize_readout_matrix(config)

with skip_run("skip", "extract_rollout_inputs") as check, check():
    # Task 9A: start latents and actions of every train and val trial, checked against the task 8 cache
    extract_rollout_inputs(config)

with skip_run("skip", "run_action_control") as check, check():
    # Task 9A: original vs within-mode swapped actions vs repeated start; saved to action_control.results_file
    run_action_control(config)

with skip_run("skip", "check_temporal_gradient") as check, check():
    # Task 9A: temporal loss alone, backward through the frozen heads, no optimizer step; saved to action_control.results_file
    check_temporal_gradient(config)


with skip_run("skip", "car_racing_dataloaders") as check, check():
    data_loaders = get_car_racing_dataloaders(config)
    batch = next(iter(data_loaders["train"]))


with skip_run("skip", "train_conv_jepa") as check, check():
    data_loaders = get_car_racing_dataloaders(config)
    train_conv_jepa(config, data_loaders)


with skip_run("skip", "constraint_dynamics") as check, check():
    results = run_dynamics_experiment(config)
    print(format_results(results))


with skip_run("skip", "train_transfer_variants") as check, check():
    for variant, variant_cfg in config["transfer"]["variants"].items():
        if not variant_cfg["active"]:
            continue
        if variant_cfg["train_dynamics"]:
            train_final_dynamics(config, variant)
        run_encoder_training(config, variant)


with skip_run("skip", "frozen_dynamics_transfer") as check, check():
    results = run_transfer_experiment(config)
    print(format_transfer(results))


with skip_run("skip", "domain_adaptation") as check, check():
    results = run_adaptation_experiment(config)
    print(format_adaptation(results))


with skip_run("skip", "common_space") as check, check():
    run_joint_experiment(config)


with skip_run("skip", "invariance_tests") as check, check():
    run_invariance_experiment(config)


with skip_run("skip", "preview_env_episode") as check, check():
    # Replay a saved episode; needs images mode and a desktop display
    preview_path = Path(config["preview"]["episode"])
    episode = load_episode(preview_path)
    play_episode(episode, preview_path, int(config["preview"]["fps"]))
