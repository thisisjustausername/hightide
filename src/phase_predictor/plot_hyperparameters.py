"""
Plot the loss curves and the final loss distribution for a single hyperparameter combination.

Uses the compact result file of the hyperparameter sweep if it already exists, otherwise computes it first.

Usage:
    python3 -m src.phase_predictor.plot_hyperparameters
"""

import os
from collections import defaultdict

import src.parameters as params
from src.phase_predictor.hyperparameter_sweep import SWEEP_DIR, config_name, run_config
from src.phase_predictor.tune_hyperparameters import (
    dataset,
    group_by_waves,
    plot_wave_stats,
    print_config,
    print_wave_stats,
)

################################################################################################
learning_rate = 0.3
patience = 50
improvement_threshold = 1e-5
loss_stop = 0.0001
steps = 600
################################################################################################


if __name__ == '__main__':
    os.makedirs(SWEEP_DIR, exist_ok=True)
    name = config_name(learning_rate, patience, improvement_threshold, loss_stop, steps)
    results = run_config(learning_rate, patience, improvement_threshold, loss_stop, steps)
    waves = defaultdict(list)
    for r in results:
        waves[r['number_of_waves']].append(r)
    min_waves = min(len(i) for i in waves.values())
    waves = {k: v[-min_waves:] for k, v in waves.items()}
    results = [r for wave_results in waves.values() for r in wave_results]
    print_config(results)
    print()
    print_wave_stats(group_by_waves(results))

    save_dir = os.path.join(params.dataset_base_path, 'hyperparameter_tuning', dataset, 'plots_final', name)
    plot_wave_stats(group_by_waves(results), save_dir, title=('Loss over iterations', 'Distribution of the final loss'))
    print(f'Saved plots to {save_dir}')
