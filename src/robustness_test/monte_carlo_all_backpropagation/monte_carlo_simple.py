"""
Monte Carlo Single-Parameter Perturbation with Latin hypercube multi start Gradient Descent and optimization over all parameters.
===================================================

For each sample (SuperWave), pick ONE subwave and perturb one of its parameters (PERTURBED_PARAM)
by every offset in PERTURBATION_INTERVAL (stepping by INTERVAL_STEPS_SIZE, from negative to positive).
All other subwaves keep their original parameters.
Track best loss per offset — produces one loss-vs-offset curve per (sample, subwave) but optimize all parameters.

Usage:
    python3 -m src.robustness_test.monte_carlo_all_backpropagation.monte_carlo_simple
"""

import json
import os
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

import src.robustness_test.monte_carlo.parameters as params
from src.phase_predictor.phase_predictor import load_sample
from src.robustness_test.monte_carlo.analysis import (
    _offset_statistics,
    plot_offset_distributions,
)
from src.robustness_test.monte_carlo.monte_carlo_simple import sweep_sample


def _to_jsonable(obj: Any) -> Any:
    """
    Recursively convert tensors / numpy values into JSON-serializable python types.

    Args:
        obj: The object to convert.
    Returns:
        Any: The object with all tensors and numpy values replaced by python types.
    """
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def organize_results(results: dict[tuple[int, int], list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """
    Organize results from sweep_sample (single start) into a dictionary ordered by offset.

    Args:
        results: A dictionary mapping (sample_idx, subwave_idx) to a list of dictionaries containing the results for each offset.
    Returns:
        dict[str, list[dict[str, Any]]]: For each offset (as string) the list of results of all waves.
    """
    offsets = defaultdict(list)
    for entries in results.values():
        for e in entries:
            offsets[str(e['offset'])].append(
                {k.removeprefix('final_'): _to_jsonable(v) for k, v in e.items() if k in [
                    'sample_index',
                    'subwave_index',
                    'offset',
                    'original_value',
                    'perturbed_value',
                    'normalized_offset',

                    'final_loss',
                    'final_phases',
                    'phase_errors',
                    'final_wave_params',
                    'losses',
                    'baseline_loss',
                    'best_start_index',
                    'all_runs',
                ]}
            )
    return dict(offsets)


def main(
    perturbed_param: str = params.PERTURBED_PARAM,
    perturbation_interval: tuple[float, float] = params.PERTURBATION_INTERVAL,
    perturbation_interval_step_size: float = params.INTERVAL_STEPS_SIZE,
    use_lhs: bool = True,
    output_dir: str | None = None
) -> None:
    """
    Orchestrate the Monte Carlo parameter perturbation experiment.

    Picks one random subwave per sample, sweeps its PERTURBED_PARAM over all offsets in
    PERTURBATION_INTERVAL sequentially, and saves the results.

    Args:
        perturbed_param (str): The parameter of the subwave to perturb.
        perturbation_interval (tuple[float, float]): The interval of perturbations to sweep.
        perturbation_interval_step_size (float): The step size of the perturbation interval.
        use_lhs (bool): Whether to use Latin hypercube sampling for multi-start optimization.
        output_dir (str | None): The directory to save the output.
    Returns:
        None
    """
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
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

    num_offsets = len(params.perturbation_offsets(perturbation_interval, perturbation_interval_step_size))
    print(f"Samples: {params.NUM_SAMPLES}, offsets per sample: {num_offsets}, total steps: {params.NUM_SAMPLES * num_offsets}")
    print(f"Perturbing '{perturbed_param}' by offsets {params.perturbation_offsets(perturbation_interval, perturbation_interval_step_size).tolist()}")
    print(f"First few sample→subwave mappings: {dict(list(sample_subwave_map.items())[:5])}")

    # Run the sweeps sequentially
    results: dict[tuple[int, int], list[dict[str, Any]]] = {}
    # results per wave
    # name: (learning rate, start interval relative to the given value for the Latin hypercube multi start or None)
    optimize_additional = {
        'angle': (0.05, (-10, 10)),
        'wavelength': (0.01, (-2, 2)),
        'amplitude': (0.01, (-1, 1)),
        'period': (3e-5, (-1, 1)),
        # TODO: temp fix, PhasePredictor overwrites the phase lr with params.LEARNING_RATE, so keep them equal
        'phase': (params.LEARNING_RATE, (-np.pi, np.pi)),
    }

    if not use_lhs:
        optimize_additional = {
            'angle': (0.15, None),
            'wavelength': (0.03, None),
            'amplitude': (0.02, None),
            'period': (0.015, None),
            # TODO: temp fix, PhasePredictor overwrites the phase lr with params.LEARNING_RATE, so keep them equal
            'phase': (params.LEARNING_RATE, None),
        }

    for sample_idx, subwave_idx in tqdm(sample_subwave_map.items(), desc='Monte Carlo parameter sweep'):
        results[(sample_idx, subwave_idx)] = sweep_sample(
            sample_idx,
            subwave_idx,
            device,
            use_multistart=False,
            optimize_additional=optimize_additional, # type: ignore
            perturbed_param=perturbed_param,
            perturbation_interval=perturbation_interval,
            perturbation_interval_step_size=perturbation_interval_step_size
        )

    # Change results from results per wave to results per offset
    offset_results = organize_results(results)

    # don't overwrite the multi-start and single start results
    if output_dir is None:
        output_dir = os.path.join(params.OUTPUT_DIR, f'all_backpropagation_{perturbed_param}{"_lhs" if use_lhs else ""}')
    os.makedirs(output_dir, exist_ok=True)

    # Statistics per offset bucket and pooled over all offsets
    all_records = [r for recs in offset_results.values() for r in recs]
    statistics = {
        'overall': _offset_statistics(all_records),
        'per_offset': {offset: _offset_statistics(recs) for offset, recs in offset_results.items()},
    }
    with open(os.path.join(output_dir, 'offset_statistics.json'), 'w') as f:
        json.dump(statistics, f, indent=2)

    plot_offset_distributions(offset_results, output_dir, perturbed_param=perturbed_param)

    with open(os.path.join(output_dir, 'offset_results.json'), 'w') as f:
        json.dump(offset_results, f, indent=2)

if __name__ == '__main__':
    main(
        use_lhs=False,
        output_dir=os.path.join(params.OUTPUT_DIR, 'all_backpropagation_angle_no_lhs_2'),
        perturbed_param='angle',
        perturbation_interval=(-10, 10),
        perturbation_interval_step_size=0.5
    )
