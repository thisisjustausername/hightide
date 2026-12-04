"""
Monte Carlo Single-Parameter Perturbation (Angle)
===================================================

For each sample (SuperWave), pick ONE subwave and sweep its parameter from 0° to 360°
in 3600 steps. At each step, set that subwave's parameter to the sweep value (0.0°,
0.1°, ..., 360.0°). All other subwaves keep their original parameters.
Run multi-start gradient descent to predict phases at each parameter.
Track best loss per parameter step — produces one loss-vs-parameter curve per (sample, subwave).

Usage:
    python3 -m src.robustness_test.monte_carlo_single_param
"""
import json
import math
import multiprocessing as mp
import os
import queue
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from src.dataset.generate_wave import SuperWave, WaveParams
from src.loss_funcs import mse
from src.phase_predictor.phase_predictor import PhasePredictor, load_sample

# ── Configuration ─────────────────────────────────────────────────────────────

BATCH_SIZE = 1000
DATASET_FOLDER = 'wave_dataset_2'

# in how many values the interval of the perturbation will be divided
# The perturbation is between 0 and 1, so 100 steps means that the interval at the end that determines in which perturbation strength the result is still acceptable will be discretized into 100 steps.
INTERVAL_STEPS = 100

# Samples to process: 0 .. NUM_SAMPLES-1
NUM_SAMPLES = 100  # change to 1000 for full run

# Angle sweep: 0° to 360° in NUM_ANGLE_STEPS steps
NUM_PARAMETER_STEPS = 360
PARAMETER_RANGE = 360 # so when steps = 36 and range = 360 then step size will be 10 degrees

NORMALIZED_STEPs_COUNT = PARAMETER_RANGE / NUM_PARAMETER_STEPS * INTERVAL_STEPS

def negative_power_of_10(x):
    if x <= 0:
        raise ValueError("Input must be positive.")
    return round(math.log10(x))

def power_of_10_exponent(x):
    k = round(math.log10(x)) if x > 0 else -1
    if k < 0 or not math.isclose(x, 10.0 ** k):
        raise ValueError(f"{x} must be 1, 10, 100, ...")
    return k
if not power_of_10_exponent(NORMALIZED_STEPs_COUNT):
    raise ValueError(f"Normalized step size {NORMALIZED_STEPs_COUNT} is not a negative power of 10. Please adjust NUM_PARAMETER_STEPS or INTERVAL_STEPS to ensure the step size is a negative power of 10. " \
        "This is important, as the normalized_discretized_offset computation uses this as assumption.")

DIGITS = power_of_10_exponent(NORMALIZED_STEPs_COUNT)
# Multi-start gradient descent
NUM_STARTS = 10
LEARNING_RATE = 1e-3
EARLY_STOPPING = 30
OPT_STEPS = 800
VERBOSE = False

# Multiprocessing
NUM_WORKERS = 32

# Output
OUTPUT_DIR = 'monte_carlo_parameter_results'

# Configure functions for computing offset of perturbed parameter
# TODO: check docstring interval
def cycle_interval(interval_len: float, normalize: bool = True) -> Callable[[float, float], float]:
    """
    Use for the parameters: parameter (and phase in theory)

    Convert error to [-pi, pi) (in code actually [-pi, pi] due to floating point precision) for interval_len 2pi.
    For interval_len 360, converts error to [-180, 180) (in code actually [-180, 180] due to floating point precision).
    Interval does not have to start at 0

    Args:
        normalize (bool): If True, normalize the image of the function will be in [-1, 1).
    Returns:
        Callable[[float, float], float]: Function that computes the wrapped difference between perturbed and real parameter values.
    """
    return lambda alpha_pred, alpha_true: (((alpha_pred - alpha_true + interval_len / 2) % (interval_len)) - interval_len / 2) / ((interval_len / 2) if normalize else 1)

# TODO: check docstring interval
def normal_interval(normalize: bool = True) -> Callable[[float, float], float]:
    """
    Use for the parameters: wavelength, amplitude, period, alpha

    Args:
        normalize (bool): If True, normalize the image of the function will be in [-1, 1).
    Returns:
        Callable[[float, float], float]: Function that computes the difference between perturbed and real parameter value.
    """
    return lambda alpha_pred, alpha_true: (alpha_pred - alpha_true) / (alpha_true if normalize else 1)


# TODO: check docstring interval
def get_offset_func(param_name: str, normalize: bool = True) -> Callable[[float, float], float]:
    """
    Get the appropriate offset function for a given parameter name.

    Args:
        param_name (str): Name of the parameter (e.g., 'parameter', 'wavelength', etc.)
        normalize (bool): If True, normalize the image of the function will be in [-1, 1).
    Returns:
        Callable[[float, float], float]: Function that computes the difference between perturbed and real parameter value.
    """
    if param_name in ['parameter', 'phase']:
        return cycle_interval(360.0 if param_name == 'parameter' else 2 * np.pi, normalize)
    elif param_name in ['wavelength', 'amplitude', 'period', 'alpha']:
        return normal_interval(normalize)
    else:
        raise ValueError(f"Unknown parameter name: {param_name}")

# ── Worker logic ──────────────────────────────────────────────────────────────

def _create_initial_phases(num_phases: int, num_starts: int, device: torch.device) -> list[Tensor]:
    """
    Create a list of initial phase seeds for multi-start optimization.

    Generates one zero-initialized tensor and (num_starts - 1) random tensors
    sampled uniformly from [0, 2π).

    Args:
        num_phases(int): Number of subwaves (phases) in the SuperWave
        num_starts(int): Total number of initial seeds to create
        device (torch.device): Torch device to place the tensors on

    Returns:
        list[Tensor]: List of initial phase tensors, each of shape (num_phases,)
    """
    start_phases = [torch.full((num_phases,), 0.0, dtype=torch.float64)]
    start_phases += [torch.rand(num_phases).double() * (2 * torch.pi) for _ in range(num_starts - 1)]
    return [s.to(device) for s in start_phases]


def _run_multi_start(
    super_wave: SuperWave,
    perturbed_params: tuple[WaveParams, ...],
    initial_phases_list: list[Tensor],
    loss_func: Callable[[Tensor, Tensor], Tensor],
    learning_rate: float,
    early_stopping: int,
    steps: int,
    device: torch.device,
) -> dict:
    """
    Run multi-start gradient descent and return the best result across all initial phase seeds.

    For each initial phase seed, runs PhasePredictor gradient descent on the perturbed
    SuperWave and tracks the run with the lowest final loss.

    Args:
        super_wave (SuperWave): Target SuperWave with ground-truth phases to match
        perturbed_params (tuple[WaveParams, ...]): Wave parameters with one subwave's parameter perturbed
        initial_phases_list (list[Tensor]): List of initial phase tensors to try as starting points
        loss_func (Callable[[Tensor, Tensor], Tensor]): Loss function to minimize during optimization
        learning_rate (float): Adam optimizer learning rate
        early_stopping (int): Patience steps before stopping on no improvement
        steps (int): Maximum number of optimization steps per run
        device (torch.device): Torch device for computation

    Returns:
        dict: best_run_idx, best_loss, best_phases, best_phase_errors,
              best_max_phase_error, best_mean_phase_error, best_diff, best_superwave
    """
    approx_wave = SuperWave(
        wave_params=perturbed_params,
        time_steps=super_wave.time_steps,
        image_shape=super_wave.image_shape,
    )

    best_idx = 0
    best_loss = float('inf')
    best_phases = None
    # best_superwave = None
    # best_diff = None
    best_wave_params = None

    for init_idx, init_phases in enumerate(initial_phases_list):
        predictor = PhasePredictor(
            original_wave=super_wave,
            approximated_wave=approx_wave,
            loss_func=loss_func,
            initial_phases=init_phases,
            learning_rate=learning_rate,
            early_stopping=early_stopping,
            device=device,
        )
        predictor.fit(steps=steps, verbose=False)

        with torch.no_grad():
            final_loss = predictor.loss(predictor.phases).item()
            # diff = predictor.difference().cpu()
            # pred_wave = predictor.generate_super_wave(predictor.phases).wave_img.cpu()

        if final_loss < best_loss:
            best_loss = final_loss
            best_idx = init_idx
            best_phases = predictor.phases.detach().cpu().numpy().copy()
            # best_superwave = pred_wave
            # best_diff = diff
            best_wave_params = predictor.predicted_wave_params

    predicted_phases_vals = best_phases if best_phases is not None else np.zeros(len(super_wave.params))
    phase_errors = np.abs(predicted_phases_vals - np.array([p['phase'] for p in super_wave.params]))

    return {
        'best_run_idx': best_idx,
        'best_loss': best_loss,
        'best_phases': best_phases.tolist() if best_phases is not None else None,
        'best_phase_errors': phase_errors.tolist(),
        'best_max_phase_error': float(np.max(phase_errors)) if best_phases is not None else float('inf'),
        'best_mean_phase_error': float(np.mean(phase_errors)) if best_phases is not None else float('inf'),
        # 'best_diff': best_diff,
        # 'best_superwave': best_superwave,
        'best_wave_params': best_wave_params,
    }


def _set_single_wave_parameter(params: tuple[WaveParams, ...], wave_index: int, parameter_deg: float) -> tuple[WaveParams, ...]:
    """
    Set the parameter of a single subwave to a given value, leaving all others unchanged.

    Args:
        params (tuple[WaveParams, ...]): Original tuple of WaveParams for all subwaves
        wave_index (int): Index of the subwave whose parameter to set
        parameter_deg (float): New parameter value in degrees for the selected subwave

    Returns:
        tuple[WaveParams, ...]: New params tuple with only the selected subwave's parameter changed
    """
    new_params = list(params)
    new_params[wave_index] = new_params[wave_index] | {'parameter': parameter_deg} # type: ignore
    return tuple(new_params)


def worker(
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    process_id: int,
    np_seed: int,
) -> None:
    """
    Worker process that pulls tasks from a queue and processes all parameter steps for one sample.

    Each worker receives a unique numpy seed so random initial phase seeds differ across processes.
    For each task, loads the sample once, creates initial phases once, then loops over all parameter
    sweep values running multi-start gradient descent for each.

    Args:
        task_queue (mp.Queue): Multiprocessing queue to pull tasks from
        result_queue (mp.Queue): Multiprocessing queue to push results to
        process_id (int): Integer ID of this worker process (used for device selection)
        np_seed (int): Random seed for numpy (torch seed is derived as np_seed + 1000)
    """
    rng = np.random.default_rng(np_seed) # noqa
    torch.manual_seed(int(np_seed.generate_state(1)[0]) + 1000) # type: ignore

    device = torch.device(f'cuda:{process_id % torch.cuda.device_count()}' if torch.cuda.is_available() else 'cpu')

    # Build parameter sweep values
    parameter_values = np.linspace(0, PARAMETER_RANGE, NUM_PARAMETER_STEPS, endpoint=False) # exclude 360 degrees

    while True:
        task = task_queue.get()
        if task is None:  # Poison pill
            task_queue.put(None)
            break

        sample_idx = task['sample_idx']
        subwave_idx = task['subwave_idx']

        # Load sample once per task
        super_wave, original_params = load_sample(
            item=sample_idx,
            device=device,
            dataset_folder=DATASET_FOLDER,
            batch_size=BATCH_SIZE,
        )

        num_phases = len(super_wave.params)
        initial_phases_list = _create_initial_phases(num_phases, NUM_STARTS, device)
        original_parameter = float(original_params[subwave_idx]['parameter'])

        offset_func = get_offset_func('parameter')

        full_spectrum_list = []
        # Loop over all parameter steps
        for parameter_step_idx, parameter_deg in enumerate(parameter_values):
            # Set ONLY the chosen subwave's parameter to the current sweep value
            perturbed_params = _set_single_wave_parameter(original_params, subwave_idx, parameter_deg)

            # Run multi-start gradient descent
            result = _run_multi_start(
                super_wave=super_wave,
                perturbed_params=perturbed_params,
                initial_phases_list=initial_phases_list,
                loss_func=mse,
                learning_rate=LEARNING_RATE,
                early_stopping=EARLY_STOPPING,
                steps=OPT_STEPS,
                device=device,
            )

            result['sample_idx'] = sample_idx
            result['subwave_idx'] = subwave_idx
            result['parameter_step_idx'] = parameter_step_idx
            result['parameter_deg'] = float(parameter_deg)
            result['original_parameter'] = original_parameter

            full_spectrum_list.append(
                {
                    'loss': result['best_loss'],
                    # 'diff': result['best_diff'].cpu().numpy(),
                    # 'superwave': result['best_superwave'].cpu().numpy(),
                    'phases': result['best_phases'],
                    'sample_index': sample_idx,
                    'subwave_index': subwave_idx,
                    'parameter_step_index': parameter_step_idx,
                    'parameter_deg': float(parameter_deg),
                    'original_parameter': original_parameter,
                    'parameter_offset': (offset := offset_func(float(parameter_deg), original_parameter)),
                    'wave_params': result['best_wave_params'],
                    'normalized_discretized_offset': round(offset, DIGITS),

                }
            )
        full_spectrum_list.sort(key=lambda x: x['normalized_discretized_offset'])

        # Put the full spectrum list on the queue once, after all parameters are done
        result_queue.put(full_spectrum_list)
            # result_queue.put(result)


# ── Main orchestration ────────────────────────────────────────────────────────

def main():
    """
    Orchestrate the Monte Carlo parameter perturbation experiment.

    Picks one random subwave per sample, generates tasks to sweep its parameter from 0 to 360 degrees,
    dispatches them to multiprocessing workers, collects results, and saves organized output.

    Returns:
        None
    """
    np.random.seed(42)
    torch.manual_seed(42)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Pre-compute all tasks: pick one random subwave per sample
    # Each task = one (sample, subwave) pair; worker processes all parameters internally
    all_tasks = []
    sample_subwave_map = {}  # sample_idx -> subwave_idx
    for sample_idx in range(NUM_SAMPLES):
        _, original_params = load_sample(
            item=sample_idx,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
            dataset_folder=DATASET_FOLDER,
            batch_size=BATCH_SIZE,
        )
        num_waves = len(original_params)
        subwave_idx = np.random.randint(0, num_waves)
        sample_subwave_map[sample_idx] = subwave_idx
        all_tasks.append({
            'sample_idx': sample_idx,
            'subwave_idx': subwave_idx,
        })

    total_tasks = len(all_tasks)
    total_steps = total_tasks * NUM_PARAMETER_STEPS
    print(f"Total tasks: {total_tasks} ({NUM_SAMPLES} samples)")
    print(f"Total steps: {total_steps} ({total_tasks} tasks × {NUM_PARAMETER_STEPS} parameters each)")
    print(f"Parameter sweep: 0 to {PARAMETER_RANGE} in {NUM_PARAMETER_STEPS} steps")
    print(f"First few sample→subwave mappings: {dict(list(sample_subwave_map.items())[:5])}")

    # Start workers with unique seeds
    ctx = mp.get_context('spawn')

    # Create queues using the same context
    task_queue: mp.Queue = ctx.Queue(maxsize=NUM_WORKERS * 4)
    result_queue: mp.Queue = ctx.Queue()
    processes = []
    num_procs = NUM_WORKERS # min(NUM_WORKERS, torch.cuda.device_count() if torch.cuda.is_available() else 1)
    base_seed = 42
    seeds = np.random.SeedSequence(base_seed).spawn(num_procs)
    for index, seed in enumerate(seeds):
        p = ctx.Process(target=worker, args=(task_queue, result_queue, index, seed))
        p.start()
        processes.append(p)

    # Enqueue tasks
    print("Enqueuing tasks...")
    for task in all_tasks:
        task_queue.put(task)

    # Enqueue poison pills
    for _ in processes:
        task_queue.put(None)

    # Collect results: each queue item is a full_spectrum_list
    # Only use the last item from each worker (contains all parameter steps)
    print(f"Processing {total_tasks} tasks...")
    worker_results = []
    completed = 0

    with tqdm(total=total_tasks, desc='Monte Carlo parameter sweep') as pbar:
        while completed < total_tasks:
            try:
                spectrum_list = result_queue.get(timeout=60)
                worker_results.append(spectrum_list)
                completed += 1
                pbar.update(1)
                pbar.set_postfix({'active_workers': sum(1 for p in processes if p.is_alive())})
            except queue.Empty:
                alive = sum(1 for p in processes if p.is_alive())
                if alive == 0:
                    print("\nERROR: All workers exited before completing all tasks.")
                    break

    # Shut down workers
    for p in processes:
        p.join()

    print(f"\nCollected {len(worker_results)} worker results.")

    # Flatten: collect all entries from the last spectrum list of each worker
    all_entries = []
    for spectrum_list in worker_results:
        if spectrum_list:
            all_entries.extend(spectrum_list)  # spectrum_list IS the full list

    # Create buckets by (sample_idx, subwave_idx, normalized_discretized_offset)
    buckets: dict[tuple[int, int], dict[float, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    # original_superwaves: dict[int, Tensor] = {}

    for entry in all_entries:
        key = (entry['sample_index'], entry['subwave_index'])
        bucket_key = entry['normalized_discretized_offset']
        buckets[key][bucket_key].append({
            'loss': entry['loss'],
            # 'diff': entry['diff'],
            # 'superwave': entry['superwave'],
            'phases': entry['phases'],
            'parameter_offset': entry['parameter_offset'],
            'parameter_deg': entry['parameter_deg'],
            'original_parameter': entry['original_parameter'],
            'wave_params': entry['wave_params'],
        })
        # original_superwaves[entry['sample_index']] = entry.get('_original_superwave', None)

    # Save results
    print("Saving results...")
    for (sample_idx, subwave_idx), parameter_buckets in buckets.items():
        folder_path = os.path.join(OUTPUT_DIR, f'sample_{sample_idx}_wave_{subwave_idx}')
        os.makedirs(folder_path, exist_ok=True)

        # Build summary per bucket
        bucket_summary = {}
        for discretized_offset, entries in sorted(parameter_buckets.items()):
            bucket_summary[str(discretized_offset)] = {
                'count': len(entries),
                'parameter_offsets': [e['parameter_offset'] for e in entries],
                'parameter_deg': [e['parameter_deg'] for e in entries],
                'original_parameter': [e['original_parameter'] for e in entries],
                'losses': [e['loss'] for e in entries],
                'wave_params': [e['wave_params'] for e in entries],
                # 'phases': [e['phases'] for e in entries],
                # 'diffs': [e['diff'].tolist() for e in entries],
                # 'superwaves': [e['superwave'].tolist() for e in entries],
                # 'original_superwaves': [original_superwaves[sample_idx].cpu().numpy().tolist() if original_superwaves[sample_idx] is not None else None for _ in entries],
            }

        with open(os.path.join(folder_path, 'buckets.json'), 'w') as f:
            json.dump(bucket_summary, f, indent=2)

        # Save diffs and superwaves per bucket
        for discretized_offset, entries in parameter_buckets.items():
            print(f'{discretized_offset}: {len(entries)} entries')
            '''
            bucket_dir = os.path.join(folder_path, f'bucket_{discretized_offset}')
            os.makedirs(bucket_dir, exist_ok=True)

            diffs_dir = os.path.join(bucket_dir, 'diffs')
            superwaves_dir = os.path.join(bucket_dir, 'superwaves')
            os.makedirs(diffs_dir, exist_ok=True)
            os.makedirs(superwaves_dir, exist_ok=True)

            for i, entry in enumerate(entries):
                save_wave(entry['diff'], diffs_dir, scale='cut')
                save_wave(entry['superwave'], superwaves_dir, scale='cut')
            '''


    # Save global index
    global_index = {
        'num_samples': NUM_SAMPLES,
        'num_parameter_steps': NUM_PARAMETER_STEPS,
        'interval_steps': INTERVAL_STEPS,
        'total_tasks': total_tasks,
        'total_entries': len(all_entries),
        'num_buckets': sum(len(parameter_buckets) for parameter_buckets in buckets.values()),
        'sample_subwave_map': {str(k): v for k, v in sample_subwave_map.items()},
        'parameter_range_deg': [0.0, 360.0],
        'hyperparameters': {
            'num_starts': NUM_STARTS,
            'learning_rate': LEARNING_RATE,
            'early_stopping': EARLY_STOPPING,
            'opt_steps': OPT_STEPS,
            'dataset_folder': DATASET_FOLDER,
            'batch_size': BATCH_SIZE,
        },
    }
    with open(os.path.join(OUTPUT_DIR, 'index.json'), 'w') as f:
        json.dump(global_index, f, indent=2)

    print(f"\nDone! Results saved to {OUTPUT_DIR}/")
    print(f"  Index: {OUTPUT_DIR}/index.json")
    print(f"  Folders: {OUTPUT_DIR}/sample_<i>_wave_<j>/")
    print(f"  Each folder: buckets.json + bucket_<offset>/ directories with diffs/ and superwaves/")


if __name__ == '__main__':
    main()
