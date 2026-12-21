"""
Plot the offset plots (loss by offset, loss ECDF, phase error by offset) of a finished perturbation run.

Reads the saved offset_results.json of the run instead of rerunning the experiment, so plot changes can be applied
to old results. The plots are written to <RESULT_DIR>/plots/ and, if COPY_DIR is set, also copied there.

Usage:
    python3 -m src.robustness_test.monte_carlo.plot_perturbation
"""

import json
import os
import shutil

import src.robustness_test.monte_carlo.parameters as params
from src.robustness_test.monte_carlo.analysis import plot_offset_distributions

################################################################################################
RESULT_DIR = os.path.join(params.OUTPUT_DIR, 'all_backpropagation_angle_no_lhs_2')
PERTURBED_PARAM = 'angle'
COPY_DIR: str | None = os.path.join('plots', PERTURBED_PARAM)  # None to only write to <RESULT_DIR>/plots
################################################################################################

PLOT_NAMES = ('loss_by_offset.png', 'loss_ecdf.png', 'phase_error_by_offset.png')


if __name__ == '__main__':
    results_path = os.path.join(RESULT_DIR, 'offset_results.json')
    with open(results_path) as f:
        offset_results = json.load(f)

    plot_offset_distributions(offset_results, RESULT_DIR, perturbed_param=PERTURBED_PARAM)
    plot_dir = os.path.join(RESULT_DIR, 'plots')
    print(f'Saved plots to {plot_dir}')

    if COPY_DIR is not None:
        os.makedirs(COPY_DIR, exist_ok=True)
        for name in PLOT_NAMES:
            shutil.copy2(os.path.join(plot_dir, name), os.path.join(COPY_DIR, name))
        print(f'Copied plots to {COPY_DIR}')
