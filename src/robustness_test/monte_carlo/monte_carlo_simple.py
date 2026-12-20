"""
Monte Carlo Single-Parameter Perturbation simple
===================================================

For each sample (SuperWave), pick ONE subwave and perturb one of its parameters (PERTURBED_PARAM)
by every offset in PERTURBATION_INTERVAL (stepping by INTERVAL_STEPS_SIZE, from negative to positive).
All other subwaves keep their original parameters.
Track best loss per offset — produces one loss-vs-offset curve per (sample, subwave).

Usage:
    python3 -m src.robustness_test.monte_carlo.monte_carlo_simple
"""

import json
import os
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

import src.robustness_test.monte_carlo.parameters as params
from src.dataset.generate_wave import SuperWave, WaveParams, wave_params_to_tensor_types
from src.loss_funcs import mse
from src.phase_predictor.phase_predictor import PhasePredictor, load_sample
from src.robustness_test.monte_carlo.analysis import (
    _i_step_statistics,
    plot_i_step_distributions,
)
from src.robustness_test.monte_carlo.utils import (
    _create_initial_phases,
    _create_lhs_starts,
    _set_single_wave_parameter,
    cycle_interval,
    get_offset_func,
    normal_interval,
)


def multi_start_optimization(
    super_wave: SuperWave,
    perturbed_params: tuple[WaveParams, ...],
    initial_phases_list: list[Tensor],
    loss_func: Callable[[Tensor, Tensor], Tensor],
    learning_rate: float,
    improvement_threshold: float,
    patience: int | None,
    loss_stop: float | None,
    steps: int,
    device: torch.device,
) -> dict:
    """
    Run multi-start gradient descent and a computationally equivalent single-start gradient descent.

    Every initial phase seed except the last one runs for `steps` steps. The last seed (zero init) is the
    single start: it runs for steps * len(initial_phases_list) steps and saves a checkpoint after every
    `steps` steps. Its first checkpoint is used as its multi-start run, so the zero init is computed only once.

    Args:
        super_wave (SuperWave): Target SuperWave with ground-truth phases to match
        perturbed_params (tuple[WaveParams, ...]): Wave parameters with one subwave's parameter perturbed
        initial_phases_list (list[Tensor]): List of initial phase tensors to try as starting points, zero init last
        loss_func (Callable[[Tensor, Tensor], Tensor]): Loss function to minimize during optimization
        learning_rate (float): Adam optimizer learning rate
        improvement_threshold (float): Minimum loss improvement that resets the patience counter
        patience (int | None): Patience steps before stopping on no improvement
        loss_stop (float | None): Stop optimization if loss falls below this value
        steps (int): Maximum number of optimization steps per multi-start run
        device (torch.device): Torch device for computation

    Returns:
        dict: all_runs (one entry per seed, each with `steps` steps), single_start_checkpoints (single start after
            k * steps steps for k = 1 .. len(initial_phases_list))
    """
    approx_wave = SuperWave(
        wave_params=perturbed_params,
        time_steps=super_wave.time_steps,
        image_shape=super_wave.image_shape,
    )

    true_phases = np.array([p['phase'] for p in super_wave.params])
    phase_offset_func = get_offset_func('phase', normalize=False)
    num_starts = len(initial_phases_list)

    all_runs = []
    single_start_checkpoints = []

    for init_idx, init_phases in enumerate(initial_phases_list):
        is_single_start = init_idx == num_starts - 1
        predictor = PhasePredictor(
            original_wave=super_wave,
            approximated_wave=approx_wave,
            loss_func=loss_func,
            initial_phases=init_phases,
            learning_rate=learning_rate,
            improvement_threshold=improvement_threshold,
            patience=patience,
            loss_stop=loss_stop,
            device=device,
        )

        if not is_single_start:
            _, early_stopping = predictor.fit(steps=steps, verbose=False)
            with torch.no_grad():
                final_loss = predictor.loss(predictor.phases).item()
            final_phases = predictor.phases.detach().cpu().numpy()
        else:
            _, early_stopping = predictor.fit(steps=steps * num_starts, verbose=False, checkpoint_every=steps)
            checkpoints = predictor.checkpoints
            # pad with the final state in case of early stopping
            checkpoints += [checkpoints[-1]] * (num_starts - len(checkpoints))

            single_start_checkpoints = [{
                'steps': (k + 1) * steps,
                'actual_steps': c['step'],
                'loss': c['loss'],
                'phases': c['phases'].tolist(),
                'phase_errors': np.abs(phase_offset_func(c['phases'], true_phases)).tolist(),
                'wave_params': predictor.wave_params_for(c['phases'], c['trainable_params']),
            } for k, c in enumerate(checkpoints)]

            # multi-start run of the zero init = first `steps` steps of the single start
            final_loss = checkpoints[0]['loss']
            final_phases = checkpoints[0]['phases']
            early_stopping = checkpoints[0]['step'] < steps

        all_runs.append({
            'run_idx': init_idx,
            'starting_phases': init_phases.detach().cpu().numpy().tolist(),
            'final_loss': final_loss,
            'final_phases': final_phases.tolist(),
            'early_stopping': early_stopping,
        })

    return {
        'all_runs': all_runs,
        'single_start_checkpoints': single_start_checkpoints,
    }


def single_start(super_wave: SuperWave,
    perturbed_params: tuple[WaveParams, ...],
    initial_phases: Tensor | None,
    loss_func: Callable[[Tensor, Tensor], Tensor],
    learning_rate: float,
    improvement_threshold: float,
    patience: int | None,
    loss_stop: float | None,
    steps: int,
    device: torch.device,
    optimize_additional: dict[str, float] | None = None
    ) -> dict:
    """
    Run single-start gradient descent.

    Args:
        super_wave (SuperWave): Target SuperWave with ground-truth phases to match
        perturbed_params (tuple[WaveParams, ...]): Wave parameters with one subwave's parameter perturbed
        initial_phases (Tensor): Initial phase tensor or starting with the given ones in perturbed_params if defined else 0 Tensor.
        loss_func (Callable[[Tensor, Tensor], Tensor]): Loss function to minimize during optimization
        learning_rate (float): Adam optimizer learning rate
        improvement_threshold (float): Minimum loss improvement that resets the patience counter
        patience (int | None): Patience steps before stopping on no improvement
        loss_stop (float | None): Stop optimization if loss falls below this value
        steps (int): Maximum number of optimization steps per multi-start run
        device (torch.device): Torch device for computation
        optimize_additional (dict[str, float] | None): Dictionary of additional parameters to optimize with their learning rates. Keys are parameter names, values are learning rates.

    Returns:
        dict:
    """

    approx_wave = SuperWave(
        wave_params=perturbed_params if optimize_additional is None else tuple(wave_params_to_tensor_types(i) for i in perturbed_params),
        time_steps=super_wave.time_steps,
        image_shape=super_wave.image_shape,
    )

    true_phases = np.array([p['phase'] for p in super_wave.params])
    phase_offset_func = get_offset_func('phase', normalize=False)

    predictor = PhasePredictor(
        original_wave=super_wave,
        approximated_wave=approx_wave,
        loss_func=loss_func,
        initial_phases=initial_phases,
        learning_rate=learning_rate,
        improvement_threshold=improvement_threshold,
        patience=patience,
        loss_stop=loss_stop,
        device=device,
        optimize_additional=optimize_additional
    )

    final_phases, early_stopping = predictor.fit(steps=steps, verbose=False, checkpoint_every=steps)
    losses = predictor.losses
    losses.append(predictor.loss(predictor.phases).item())
    return {
        'early_stopping_used': early_stopping,
        'final_loss': losses[-1],
        'final_phases': final_phases.tolist(),
        'true_phases': true_phases.tolist(),
        'phase_errors': np.abs(phase_offset_func(final_phases, true_phases)).tolist(),
        'losses': losses,
        'final_wave_params': predictor.predicted_wave_params,
    }


def lhs_multi_start(
    super_wave: SuperWave,
    start_params_list: list[tuple[WaveParams, ...]],
    initial_phases: Tensor | None,
    loss_func: Callable[[Tensor, Tensor], Tensor],
    learning_rate: float,
    improvement_threshold: float,
    patience: int | None,
    loss_stop: float | None,
    steps: int,
    device: torch.device,
    optimize_additional: dict[str, float],
) -> dict:
    """
    Run single_start once per starting point (e.g. from _create_lhs_starts) and keep the best run.

    Args:
        super_wave (SuperWave): Target SuperWave with ground-truth phases to match
        start_params_list (list[tuple[WaveParams, ...]]): Starting wave parameters per start, baseline (given parameters) first
        initial_phases (Tensor | None): Initial phase tensor used for every start, if None the phases of each start's params are used
        loss_func (Callable[[Tensor, Tensor], Tensor]): Loss function to minimize during optimization
        learning_rate (float): Adam optimizer learning rate of the phases
        improvement_threshold (float): Minimum loss improvement that resets the patience counter
        patience (int | None): Patience steps before stopping on no improvement
        loss_stop (float | None): Stop optimization if loss falls below this value
        steps (int): Maximum number of optimization steps per start
        device (torch.device): Torch device for computation
        optimize_additional (dict[str, float]): Additional parameters to optimize with their learning rates

    Returns:
        dict: all_runs (one entry per start without the loss curve), best (single_start result with lowest final loss),
            best_start_index, baseline (single_start result of the first start)
    """
    results = [single_start(
        super_wave=super_wave,
        perturbed_params=start_params,
        initial_phases=initial_phases if initial_phases is not None else torch.tensor([float(p['phase']) for p in start_params], dtype=torch.float64),
        loss_func=loss_func,
        learning_rate=learning_rate,
        improvement_threshold=improvement_threshold,
        patience=patience,
        loss_stop=loss_stop,
        steps=steps,
        device=device,
        optimize_additional=optimize_additional,
    ) for start_params in start_params_list]

    best_start_index = int(np.argmin([r['final_loss'] for r in results]))
    return {
        'all_runs': [{
            'start_index': k,
            'start_wave_params': start_params,
            'final_loss': r['final_loss'],
            'final_wave_params': r['final_wave_params'],
            'early_stopping_used': r['early_stopping_used'],
            'steps': len(r['losses']) - 1,
        } for k, (start_params, r) in enumerate(zip(start_params_list, results))],
        'best': results[best_start_index],
        'best_start_index': best_start_index,
        'baseline': results[0],
    }


def _runs_for_starts(all_runs: list[dict[str, Any]], i: int) -> list[dict[str, Any]]:
    """
    Get the runs of a multi-start optimization with i starts: the zero init (last run) and the first i - 1 random inits.

    Args:
        all_runs (list[dict[str, Any]]): All runs of multi_start_optimization, zero init last
        i (int): Number of starts

    Returns:
        list[dict[str, Any]]: The i runs used for multi-start with i starts
    """
    return all_runs[-1:] + all_runs[:i - 1]



def sweep_sample(
    sample_idx: int,
    subwave_idx: int,
    device: torch.device,
    use_multistart: bool = True,
    optimize_additional: dict[str, tuple[float, tuple[float, float] | None]] | None = None,
    perturbed_param: str = params.PERTURBED_PARAM,
    perturbation_interval: tuple[float, float] = params.PERTURBATION_INTERVAL,
    perturbation_interval_step_size: float = params.INTERVAL_STEPS_SIZE,
) -> list[dict[str, Any]]:
    """
    Sweep PERTURBED_PARAM of one subwave over all PERTURBATION_OFFSETS (negative to positive).

    Loads the sample once, creates initial phases once, then runs multi-start gradient
    descent for every offset.

    use_mutlistart only activates the phase-multistart.
    If multistart on all parameters has to be used set use multistart to false and add all params including phase to optimize additional
    and add an interval to all that should use mutlistart.

    Args:
        sample_idx (int): Index of the sample in the dataset
        subwave_idx (int): Index of the subwave whose parameter gets perturbed
        device (torch.device): Torch device for computation
        use_multistart (bool): Whether to use multi-start optimization or single-start optimization
        optimize_additional (dict[str, tuple[float, tuple[float, float] | None]] | None): Additional parameters to optimize. Keys are parameter names,
            values are (learning rate, start interval). If any start interval is set, a Latin hypercube multi start over all subwaves is used,
            the interval is relative to the given value in the parameter's own units. Only used for single start (use_multistart=False).
        perturbed_param (str): The parameter of the subwave to perturb.
        perturbation_interval (tuple[float, float]): The interval of perturbations to sweep.
        perturbation_interval_step_size (float): The step size of the perturbation interval.
    Returns:
        list[dict[str, Any]]: One entry per offset, in ascending offset order
    """
    super_wave, original_params = load_sample(
        item=sample_idx,
        device=device,
        dataset_folder=params.DATASET_FOLDER,
        batch_size=params.BATCH_SIZE,
        set_global_params=params.GLOBAL_WAVE_PARAMS
    )

    original_value = float(original_params[subwave_idx][perturbed_param])
    offset_func = get_offset_func(perturbed_param)

    lrs = {k: lr for k, (lr, _) in optimize_additional.items()} if optimize_additional is not None else None
    intervals = {k: interval for k, (_, interval) in optimize_additional.items() if interval is not None} if optimize_additional is not None else {}
    use_lhs = not use_multistart and bool(intervals)

    entries = []
    for step_idx, offset in enumerate(params.perturbation_offsets(perturbation_interval, perturbation_interval_step_size)):
        perturbed_value = original_value + float(offset)
        perturbed_params = _set_single_wave_parameter(original_params, subwave_idx, perturbed_param, perturbed_value)

        kwargs = {
            'super_wave': super_wave,
            'perturbed_params': perturbed_params,
            ('initial_phases_list' if use_multistart else 'initial_phases'): _create_initial_phases(len(super_wave.params), params.NUM_STARTS, device) if use_multistart else torch.full((len(super_wave.params),), 0.0, dtype=torch.float64),
            'loss_func': mse,
            'learning_rate': params.LEARNING_RATE,
            'improvement_threshold': params.IMPROVEMENT_THRESHOLD,
            'patience': params.PATIENCE,
            'loss_stop': params.LOSS_STOP,
            'steps': params.OPT_STEPS,
            'device': device,
        }
        if lrs is not None:
            kwargs['optimize_additional'] = lrs
        if use_lhs:
            kwargs.pop('perturbed_params')
            lhs_params = perturbed_params
            if 'phase' in intervals:
                # sample phases around 0 instead of the true phases, start phases are taken from the start params
                for j in range(len(lhs_params)):
                    lhs_params = _set_single_wave_parameter(lhs_params, j, 'phase', 0.0)
                kwargs['initial_phases'] = None
            kwargs['start_params_list'] = _create_lhs_starts(lhs_params, intervals, params.LHS_NUM_STARTS, seed=int(np.random.randint(2**31)))
            result = lhs_multi_start(**kwargs)
        else:
            result = multi_start_optimization(**kwargs) if use_multistart else single_start(**kwargs)

        diction = {
            'sample_index': sample_idx,
            'subwave_index': subwave_idx,
            'step_index': step_idx,

            'offset': float(offset),
            'original_value': original_value,
            'perturbed_value': perturbed_value,
            'normalized_offset': offset_func(perturbed_value, original_value),
            'original_wave_params': original_params
        }
        if use_multistart:
            diction = diction | {
                'single_init_loss': (first := result['single_start_checkpoints'][0])['loss'],
                'single_init_phases': first['phases'],
                'single_init_phase_errors': first['phase_errors'],
                'single_init_wave_params': first['wave_params'],
                'single_start_checkpoints': result['single_start_checkpoints'],
                'all_runs': result['all_runs']
            # single start with the same amount of steps as one multi-start run
            }
        elif use_lhs:
            best = result['best']
            diction = diction | {
                'final_loss': best['final_loss'],
                'final_phases': best['final_phases'],
                'phase_errors': best['phase_errors'],
                'losses': best['losses'],
                'final_wave_params': best['final_wave_params'],
                'baseline_loss': result['baseline']['final_loss'],
                'best_start_index': result['best_start_index'],
                'all_runs': result['all_runs'],
            }
        else:
            diction = diction | {
                'final_loss': result['final_loss'],
                'final_phases': result['final_phases'],
                'phase_errors': result['phase_errors'],
                'losses': result['losses'],
                'final_wave_params': result['final_wave_params']
            }
        entries.append(diction)

    return entries


def organize_results(results: dict) -> tuple[dict, dict]:
    """
    Organize results from sweep_sample into three dictionaries each ordered by offset:
    1. i_step_improvements: For each variant of multistart (from 1 start to NUM_STARTS) for each offset (list of waves) show the improvement in loss compared to single-start optimization (with the same amount of iterations)
    2. single_start_offsets: For each offset (list of waves) for single-start optimization

    Args:
        results (dict): Dictionary of results from sweep_sample, keyed by (sample_idx, subwave_idx): output of sweep_sample
    Returns:
        tuple[dict, dict]: i_step_improvements, single_start_offsets
    """
    # Results for each offset (list of waves)
    single_start_offsets = defaultdict(list)

    # Results for each variant of multistart (from 2 starts to NUM_STARTS) for each offset (list of waves) for multi-start optimization with i starts (2 <= i <= NUM_STARTS)
    i_step_improvements = defaultdict(lambda : defaultdict(list))
    for (sample_idx, subwave_idx), entries in results.items():
        folder_path = os.path.join(params.OUTPUT_DIR, f'sample_{sample_idx}_wave_{subwave_idx}')
        os.makedirs(folder_path, exist_ok=True)

        # Single and multi init results (run 0 = zero init)
        for e in entries:
            single_start_offsets[str(e['offset'])].append(
                {k.removeprefix('single_init_'): v for k, v in e.items() if k in [
                    'sample_index',
                    'subwave_index',
                    'offset',
                    'original_value',
                    'perturbed_value',
                    'normalized_offset',

                    'single_init_loss',
                    'single_init_phases',
                    'single_init_phase_errors',
                    'single_init_wave_params'
                ]}
            )

            for i in range(1, params.NUM_STARTS+1):
                best_run = min(_runs_for_starts(e['all_runs'], i), key=lambda a: a['final_loss'])
                # single start with the same total amount of steps (i * OPT_STEPS)
                single_loss = e['single_start_checkpoints'][i - 1]['loss']
                i_step_improvements[i][str(e['offset'])].append({
                    'sample_index': e['sample_index'],
                    'subwave_index': e['subwave_index'],
                    'offset': e['offset'],
                    'original_value': e['original_value'],
                    'perturbed_value': e['perturbed_value'],
                    'normalized_offset': e['normalized_offset'],

                    'loss': (loss := best_run['final_loss']),
                    'loss_gain': (loss_gain := single_loss - loss),
                    'relative_gain': loss_gain / single_loss,
                    'multi_start_improved': loss < single_loss, # alternatively check whether loss_gain > 0

                    'best_run_idx': best_run['run_idx'],
                    'single_init_loss': single_loss,
                    'single_steps': i * params.OPT_STEPS,
                })
    return i_step_improvements, single_start_offsets

# ── Main orchestration ────────────────────────────────────────────────────────

def main():
    """
    Orchestrate the Monte Carlo parameter perturbation experiment.

    Picks one random subwave per sample, sweeps its PERTURBED_PARAM over all offsets in
    PERTURBATION_INTERVAL sequentially, and saves the results.

    Returns:
        None
    """
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(params.OUTPUT_DIR, exist_ok=True)

    # Pick one random subwave per sample
    # TODO: don't pick randomly for small_big waves
    sample_subwave_map: dict[int, int] = {}
    for sample_idx in range(params.NUM_SAMPLES):
        _, original_params = load_sample(
            item=sample_idx,
            device=device,
            dataset_folder=params.DATASET_FOLDER,
            batch_size=params.BATCH_SIZE,
            set_global_params=params.GLOBAL_WAVE_PARAMS
        )
        sample_subwave_map[sample_idx] = int(np.random.randint(0, len(original_params)))

    num_offsets = len(params.perturbation_offsets())
    print(f"Samples: {params.NUM_SAMPLES}, offsets per sample: {num_offsets}, total steps: {params.NUM_SAMPLES * num_offsets}")
    print(f"Perturbing '{params.PERTURBED_PARAM}' by offsets {params.perturbation_offsets().tolist()}")
    print(f"First few sample→subwave mappings: {dict(list(sample_subwave_map.items())[:5])}")

    # Run the sweeps sequentially
    results: dict[tuple[int, int], list[dict[str, Any]]] = {}
    # results per wave
    for sample_idx, subwave_idx in tqdm(sample_subwave_map.items(), desc='Monte Carlo parameter sweep'):
        results[(sample_idx, subwave_idx)] = sweep_sample(sample_idx, subwave_idx, device)

    # Change results from results per wave to results per offset
    print("Saving results...")

    i_step_improvements, single_start_offsets = organize_results(results)


    # Statistics per i step: per offset bucket and pooled over all offsets
    i_step_statistics = {}
    for i, buckets in sorted(i_step_improvements.items()):
        is_last = i == params.NUM_STARTS
        all_records = [r for recs in buckets.values() for r in recs]
        i_step_statistics[str(i)] = {
            'overall': _i_step_statistics(all_records, is_last=is_last),
            'per_offset': {offset: _i_step_statistics(recs, is_last=is_last) for offset, recs in buckets.items()},
        }
    with open(os.path.join(params.OUTPUT_DIR, 'i_step_improvement_statistics.json'), 'w') as f:
        json.dump(i_step_statistics, f, indent=2)

    plot_i_step_distributions(i_step_improvements, params.OUTPUT_DIR)

if __name__ == '__main__':
    main()
