
import numpy as np
from src import image_size

# ── Configuration ─────────────────────────────────────────────────────────────

BATCH_SIZE = 1000
DATASET_FOLDER = 'wave_dataset_small_big/small_small'

# Parameter of the selected subwave that gets perturbed
PERTURBED_PARAM = 'angle'


# Samples to process: 0 .. NUM_SAMPLES-1
NUM_SAMPLES = 10  # change to 50 for full run

# Multi-start gradient descent
NUM_STARTS = 10
LEARNING_RATE = 5e-3
PATIENCE = 30
IMPROVEMENT_THRESHOLD = 1e-6
OPT_STEPS = 800
VERBOSE = False

# Additive offsets (in the parameter's own units) applied to the original value,
# swept from PERTURBATION_INTERVAL[0] to PERTURBATION_INTERVAL[1] (inclusive) in steps of INTERVAL_STEPS_SIZE
PERTURBATION_INTERVAL: tuple[float, float] = (-10, 10)
INTERVAL_STEPS_SIZE = 2

#######################################################################################################################################################
# TODO: remove, temp only
NUM_SAMPLES = 10
NUM_STARTS = 4
OPT_STEPS = 10_000
IMPROVEMENT_THRESHOLD = 1e-5
PATIENCE = 30
INTERVAL_STEPS_SIZE = 2
#######################################################################################################################################################

PERTURBATION_OFFSETS = np.concatenate([
    -np.arange(INTERVAL_STEPS_SIZE, - PERTURBATION_INTERVAL[0] + (half_step := INTERVAL_STEPS_SIZE / 2), INTERVAL_STEPS_SIZE)[::-1],
    np.arange(0, PERTURBATION_INTERVAL[1] + half_step, INTERVAL_STEPS_SIZE),
])


TRULY_GLOBAL_PARAMS = {
    'resolution_px_per_km': 2,
    'resolution_seconds_per_time_step': 30,
    'img_shape': image_size,
    'timestep': 0,
}
ADDITIONAL_GLOBAL_PARAMS = {
    'alpha': 1.0
}

GLOBAL_WAVE_PARAMS = TRULY_GLOBAL_PARAMS | ADDITIONAL_GLOBAL_PARAMS

# Output
OUTPUT_DIR = 'monte_carlo_parameter_results'

# Statistics
LOSS_THRESHOLDS = [1e-4, 1e-3, 1e-2, 1e-1]  # report fraction of runs with loss < L for each L
NUM_HIST_BINS = 20  # number of bins for all distributions
