# hightide
Extract wave parameters from images

# Scope
## Background
Hydroxyl (OH) airglow is a chemiluminescent layer in the mesosphere (~87 km altitude) and a tracer for
middle-atmosphere dynamics. Atmospheric gravity waves passing through this layer produce translucent,
overlapping wave patterns in all-sky imagery. Locally, these patterns can be approximated as a linear
superposition of N 2D plane waves (subwaves), each described by its amplitude, wavelength, propagation
angle, period and phase. Recovering these parameters is relevant for studying atmospheric energy
transport and for sky-correction at ground-based observatories such as the Very Large Telescope (VLT).

This project follows an analysis-by-synthesis approach: wave parameters are estimated by rendering
image time series with a fully differentiable PyTorch wave simulator and backpropagating the
reconstruction loss between rendered and observed images directly into the parameters.

## Objectives
1. **Phase prediction**: For a time series of images of overlapping waves, predict the phases of all
   subwaves, given their remaining parameters (amplitude, wavelength, angle, period).
2. **Robustness to perturbed parameters**: Predict the phases when the remaining parameters are not
   known exactly but perturbed (offset from ground truth), and evaluate how prediction quality degrades
   with the magnitude of the perturbation (e.g. Monte Carlo and boundary-search experiments).
3. **Parameter refinement**: Jointly optimize the perturbed parameters of all subwaves together with the
   phases, so that the estimates move back towards the ground-truth values.

# Setup
Set up the virtual environment and install the required dependencies.
```bash
uv venv --python 3.13 venv
source venv/bin/activate
uv pip install -r requirements.txt
```

# Generate Dataset
To generate the dataset containing timeseries of overlapping waves, run following command.
```bash
python3 -m src.dataset.generate_dataset
```

# Predict Phases
To predict the phases of the waves in the dataset, run following command.\
For each wave timeseries, made up of timesteps each containing an image of overlapping waves, it predicts the phases of all waves.
```bash
python3 -m src.phase_predictor.phase_predictor
```
Visualizations of the predictions are saved to `datasets/visualizations/<dataset>/`.

# Hyperparameter Tuning
To tune the hyperparameters of the phase predictor, run phase prediction on the first `samples_amount` samples of
`wave_dataset_2` with one configuration of `learning_rate`, `patience`, `improvement_threshold`, `loss_stop` and `steps`.
The configuration and a `RUN` id are set at the top of `src/phase_predictor/tune_hyperparameters.py`.\
The raw results are saved to `datasets/hyperparameter_tuning/<dataset>/<RUN>_raw.json`. Statistics are printed
per number of subwaves: average/median steps and loss, share of early stopping (patience vs. loss stop) and phase
differences. To re-analyse an existing run without recomputing it, use `load_results` instead of `test_hyperparameter_tuning`.
```bash
python3 -m src.phase_predictor.tune_hyperparameters
```
The results of previous runs are recorded in `src/phase_predictor/hyperparameter_results.txt`.

# Robustness to Parameter Perturbation & Single- vs Multi-Start
The experiment in `src/robustness_test/monte_carlo/` tests how phase prediction degrades when a wave parameter is
not known exactly. It also tests whether multi-start gradient descent beats single-start gradient descent with the same
amount of computation.

**Perturbation:** One random subwave is picked for each of the `NUM_SAMPLES` samples. Its `PERTURBED_PARAM` (angle, wavelength,
amplitude or period) is offset additively over `PERTURBATION_INTERVAL` in steps of `INTERVAL_STEPS_SIZE`. All other
parameters keep their ground-truth values. The phases are then predicted for every offset. The offset is also stored
normalized: the angle is wrapped and divided by 180°, and the other parameters use the relative error (`get_offset_func` in `utils.py`).

**Single- vs multi-start:**
* Multi-start runs `NUM_STARTS` starts of `OPT_STEPS` steps each: the zero initialization plus `NUM_STARTS - 1`
  uniformly random phase initializations in [0, 2π).
* Single-start runs the zero initialization for `NUM_STARTS · OPT_STEPS` steps, with a checkpoint every `OPT_STEPS` steps.
* For every i = 1 … `NUM_STARTS`, the best of the first i starts is compared to the single start after i · `OPT_STEPS` steps.
  The comparison reports the loss, the absolute and relative loss gain, and whether multi-start improved.

**Joint parameter refinement (optional):** `sweep_sample(..., use_multistart=False, optimize_additional={param: (lr, start_interval)})`
also optimizes further parameters, using a Latin hypercube multi-start (`LHS_NUM_STARTS`) over all subwaves.

The configuration is set in `parameters.py`: dataset folder, number of samples, perturbed parameter and interval, gradient
descent settings and `OUTPUT_DIR`. The experiment itself is in `monte_carlo_simple.py`, statistics and plots are in
`analysis.py`, and helpers are in `utils.py`.
```bash
python3 -m src.robustness_test.monte_carlo.monte_carlo_simple
```
The results are saved to `monte_carlo_parameter_results/`:
* `i_step_improvement_statistics.json`: statistics for every number of starts i, both overall and per offset
* `plots/`:
  * `loss_vs_starts.png`: loss per number of starts, single vs. multi-start (log scale)
  * `loss_ecdf.png`: ECDF of the loss per number of starts, single vs. multi-start
  * `loss_gain_vs_starts.png`: absolute loss gain over single-start per number of starts
  * `relative_gain_vs_starts.png`: relative loss gain over single-start per number of starts
  * `single_vs_multi_scatter.png`: single-start loss vs. loss with `NUM_STARTS` starts per run
  * `relative_gain_by_offset.png`: relative gain with `NUM_STARTS` starts per perturbation offset
  * `loss_by_offset.png`: median loss per offset with 25–75 % and min–max bands, single-start vs. `NUM_STARTS` starts
* `sample_<i>_wave_<j>/`: one folder per sample and perturbed subwave

A run takes several hours per sample, so start it inside `screen` or `tmux`.

# TODOs
* Save original wave params and predicted wave params and approx. wave params and compare
* 1 deg or more might be good (sufficient)
