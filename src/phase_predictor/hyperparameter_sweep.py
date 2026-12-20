"""
Hyperparameter sweep for the phase predictor
============================================

Runs `test_hyperparameter_tuning` from `tune_hyperparameters.py` for every combination of the values below,
prints the same statistics as its `__main__` block per combination and a ranking over all combinations at the end.
Combinations run in parallel in NUM_WORKERS processes, distributed round robin over the available GPUs.

Per combination a compact result file (without the images) is saved to
`datasets/hyperparameter_tuning/<dataset>/sweep/<name>.json`. Existing files are loaded instead of recomputed,
so an interrupted sweep can be resumed by just restarting it.

Usage:
    python3 -m src.phase_predictor.hyperparameter_sweep
"""

import itertools
import multiprocessing as mp
import os

import numpy as np
import orjson
import torch
from tqdm import tqdm

import src.parameters as params
from src.phase_predictor.tune_hyperparameters import (
    dataset,
    group_by_waves,
    plot_wave_stats,
    print_config,
    print_wave_stats,
    test_hyperparameter_tuning,
)

################################################################################################
# Sweep configuration: every combination is tested
LEARNING_RATES = [0.01, 0.03, 0.1, 0.3]
PATIENCES = [10, 25, 50]
IMPROVEMENT_THRESHOLDS = [1e-5, 1e-6, 1e-7]
LOSS_STOPS = [1e-4, 1e-5, 1e-7]
STEPS = 600

# number of combinations computed in parallel (each run only uses a small part of a GPU)
NUM_WORKERS = 16

# a sample counts as solved if all of its phases are within this distance (radians, modulo 2π) of the true phases
PHASE_TOLERANCE = 0.05
################################################################################################

SWEEP_DIR = os.path.join(params.dataset_base_path, 'hyperparameter_tuning', dataset, 'sweep')
# large tensors that are not stored in the compact result files
EXCLUDED_KEYS = {'diff', 'pred_wave', 'original_wave'}


def config_name(learning_rate: float, patience: int, improvement_threshold: float, loss_stop: float, steps: int) -> str:
    """
    Get the file name of a hyperparameter combination.

    Args:
        learning_rate (float): Learning rate for the optimizer.
        patience (int): Number of steps without improvement before stopping.
        improvement_threshold (float): Minimum improvement that resets the patience counter.
        loss_stop (float): Loss value at which training is stopped.
        steps (int): Maximum number of training steps.
    Returns:
        str: Name identifying the combination.
    """
    return f'lr{learning_rate:g}_p{patience}_it{improvement_threshold:g}_ls{loss_stop:g}_s{steps}'


def run_config(learning_rate: float, patience: int, improvement_threshold: float, loss_stop: float, steps: int) -> list[dict]:
    """
    Run (or load if already computed) one hyperparameter combination.

    Args:
        learning_rate (float): Learning rate for the optimizer.
        patience (int): Number of steps without improvement before stopping.
        improvement_threshold (float): Minimum improvement that resets the patience counter.
        loss_stop (float): Loss value at which training is stopped.
        steps (int): Maximum number of training steps.
    Returns:
        list[dict]: Compact results (without images) for each sample.
    """
    path = os.path.join(SWEEP_DIR, config_name(learning_rate, patience, improvement_threshold, loss_stop, steps) + '.json')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return orjson.loads(f.read())

    results = test_hyperparameter_tuning(
        learning_rate=learning_rate,
        patience=patience,
        improvement_threshold=improvement_threshold,
        loss_stop=loss_stop,
        steps=steps,
        save_raw=False,
        show_progress=False,
    )
    results = [{k: v for k, v in r.items() if k not in EXCLUDED_KEYS} for r in results]
    with open(path, 'wb') as f:
        f.write(orjson.dumps(results))
    return results


def wrapped_phase_errors(result: dict) -> np.ndarray:
    """
    Get the absolute phase errors of a sample, wrapped to [0, π] since phases are periodic.

    Args:
        result (dict): Result of a single sample.
    Returns:
        np.ndarray: Absolute phase error per subwave.
    """
    diff = np.array(result['phases']) - np.array(result['original_phases'])
    return np.abs((diff + np.pi) % (2 * np.pi) - np.pi)


def summarize(name: str, results: list[dict]) -> dict:
    """
    Summarize the results of one hyperparameter combination.

    Args:
        name (str): Name of the combination.
        results (list[dict]): Results for each sample.
    Returns:
        dict: Summary statistics of the combination.
    """
    max_errors = np.array([wrapped_phase_errors(r).max() for r in results])
    return {
        'name': name,
        **{k: results[0][k] for k in ['learning_rate', 'patience', 'improvement_threshold', 'loss_stop', 'steps']},
        'solved': float(np.mean(max_errors < PHASE_TOLERANCE)),
        'median_max_phase_error': float(np.median(max_errors)),
        'median_loss': float(np.median([r['loss'] for r in results])),
        'mean_loss': float(np.mean([r['loss'] for r in results])),
        'mean_steps': float(np.mean([r['actual_steps'] for r in results])),
        'hit_max_steps': float(np.mean([r['early_stopping'] is None for r in results])),
    }


def print_ranking(summaries: list[dict]) -> None:
    """
    Print all combinations ranked by fraction of solved samples (higher is better), then mean steps (lower is better).

    Args:
        summaries (list[dict]): Summaries of all combinations.
    """
    ranked = sorted(summaries, key=lambda s: (-s['solved'], s['mean_steps']))
    print(f"\n{'rank':>4}  {'name':<40} {'solved':>7} {'med err':>9} {'med loss':>10} {'mean loss':>10} {'steps':>8} {'max steps':>9}")
    for i, s in enumerate(ranked, 1):
        print(
            f"{i:>4}  {s['name']:<40} {s['solved']:>7.1%} {s['median_max_phase_error']:>9.2e} {s['median_loss']:>10.2e} "
            f"{s['mean_loss']:>10.2e} {s['mean_steps']:>8.1f} {s['hit_max_steps']:>9.1%}"
        )


def _init_worker(gpu_queue: "mp.Queue[int]") -> None:
    """
    Pin the worker process to one GPU, so torch.device('cuda') inside the tuning code refers to it.

    Args:
        gpu_queue (mp.Queue[int]): Queue with one GPU index per worker.
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_queue.get())


def _run_config_worker(config: tuple[float, int, float, float]) -> tuple[str, list[dict]]:
    """
    Run one hyperparameter combination in a worker process.

    Args:
        config (tuple[float, int, float, float]): learning_rate, patience, improvement_threshold, loss_stop
    Returns:
        tuple[str, list[dict]]: Name of the combination and its results.
    """
    return config_name(*config, STEPS), run_config(*config, STEPS)


def main() -> None:
    """
    Run every hyperparameter combination in parallel, print the statistics per combination and the final ranking.
    """
    os.makedirs(SWEEP_DIR, exist_ok=True)
    configs = list(itertools.product(LEARNING_RATES, PATIENCES, IMPROVEMENT_THRESHOLDS, LOSS_STOPS))

    # spawn, since CUDA can't be used in forked processes
    ctx = mp.get_context('spawn')
    num_workers = min(NUM_WORKERS, len(configs))
    num_gpus = max(torch.cuda.device_count(), 1)
    gpu_queue = ctx.Queue()
    for i in range(num_workers):
        gpu_queue.put(i % num_gpus)

    summaries = []
    with ctx.Pool(num_workers, initializer=_init_worker, initargs=(gpu_queue,)) as pool:
        for name, results in tqdm(pool.imap_unordered(_run_config_worker, configs), total=len(configs), desc='Hyperparameter sweep'):
            tqdm.write(f'\n========== [{len(summaries) + 1}/{len(configs)}] {name} ==========')
            print_config(results)
            print()
            print_wave_stats(group_by_waves(results))
            plot_wave_stats(group_by_waves(results), os.path.join(SWEEP_DIR, 'plots', name))
            summaries.append(summarize(name, results))

            # save after every combination, so the summary is usable while the sweep is still running
            with open(os.path.join(SWEEP_DIR, 'summary.json'), 'wb') as f:
                f.write(orjson.dumps(summaries, option=orjson.OPT_INDENT_2))

    print_ranking(summaries)


if __name__ == '__main__':
    main()
