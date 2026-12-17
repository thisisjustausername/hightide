

from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import qmc
from torch import Tensor

from src.dataset.generate_wave import WaveParams


# Configure functions for computing offset of perturbed parameter
# TODO: check docstring interval
def cycle_interval(interval_len: float, normalize: bool = True) -> Callable[[float | np.ndarray, float | np.ndarray], float | np.ndarray]:
    """
    Use for the parameters: angle (and phase in theory)

    Convert error to [-pi, pi) (in code actually [-pi, pi] due to floating point precision) for interval_len 2pi.
    For interval_len 360, converts error to [-180, 180) (in code actually [-180, 180] due to floating point precision).
    Interval does not have to start at 0

    Args:
        normalize (bool): If True, normalize the image of the function will be in [-1, 1).
    Returns:
        Callable[[float | np.ndarray, float | np.ndarray], float | np.ndarray]: (Pred, True) |-> offset; Function that computes the wrapped difference between perturbed and real parameter values.
    """
    return lambda alpha_pred, alpha_true: (((alpha_pred - alpha_true + interval_len / 2) % (interval_len)) - interval_len / 2) / ((interval_len / 2) if normalize else 1)

# TODO: check docstring interval
def normal_interval(normalize: bool = True) -> Callable[[float | np.ndarray, float | np.ndarray], float | np.ndarray]:
    """
    Use for the parameters: wavelength, amplitude, period, alpha

    Args:
        normalize (bool): If True, normalize the image of the function will be in [-1, 1).
    Returns:
        Callable[[float | np.ndarray, float | np.ndarray], float | np.ndarray]: (Pred, True) |-> offset; Function that computes the difference between perturbed and real parameter value.
    """
    return lambda alpha_pred, alpha_true: (alpha_pred - alpha_true) / (alpha_true if normalize else 1)


# TODO: check docstring interval
def get_offset_func(param_name: str, normalize: bool = True) -> Callable[[float | np.ndarray, float | np.ndarray], float | np.ndarray]:
    """
    Get the appropriate offset function for a given parameter name.

    Args:
        param_name (str): Name of the parameter (e.g., 'angle', 'wavelength', etc.)
        normalize (bool): If True, normalize the image of the function will be in [-1, 1).
    Returns:
        Callable[[float | np.ndarray, float | np.ndarray], float | np.ndarray]: (Pred, True) |-> offset; Function that computes the difference between perturbed and real parameter value.
    """
    if param_name in ['angle', 'phase']:
        return cycle_interval(360.0 if param_name == 'angle' else 2 * np.pi, normalize)
    elif param_name in ['wavelength', 'amplitude', 'period', 'alpha']:
        return normal_interval(normalize)
    else:
        raise ValueError(f"Unknown parameter name: {param_name}")

# ── Sweep logic ───────────────────────────────────────────────────────────────

def _create_initial_phases(num_phases: int, num_starts: int, device: torch.device) -> list[Tensor]:
    """
    Create a list of initial phase seeds for multi-start optimization.

    Generates (num_starts - 1) random tensors sampled uniformly from [0, 2π)
    followed by one zero-initialized tensor as the last element.

    Args:
        num_phases(int): Number of subwaves (phases) in the SuperWave
        num_starts(int): Total number of initial seeds to create
        device (torch.device): Torch device to place the tensors on

    Returns:
        list[Tensor]: List of initial phase tensors, each of shape (num_phases,)
    """
    start_phases = [torch.rand(num_phases).double() * (2 * torch.pi) for _ in range(num_starts - 1)]
    start_phases.append(torch.full((num_phases,), 0.0, dtype=torch.float64))
    return [s.to(device) for s in start_phases]



def _set_single_wave_parameter(
    params: tuple[WaveParams, ...],
    wave_index: int,
    param_name: str,
    value: float,
) -> tuple[WaveParams, ...]:
    """
    Set one parameter of a single subwave to a given value, leaving all others unchanged.

    Args:
        params (tuple[WaveParams, ...]): Original tuple of WaveParams for all subwaves
        wave_index (int): Index of the subwave whose parameter to set
        param_name (str): Name of the parameter to set (e.g. 'angle')
        value (float): New value for that parameter

    Returns:
        tuple[WaveParams, ...]: New params tuple with only the selected subwave's parameter changed
    """
    new_params = list(params)
    new_params[wave_index] = new_params[wave_index] | {param_name: value}  # type: ignore
    return tuple(new_params)


# parameters that have to stay positive when sampling starting points
POSITIVE_PARAMS = {'wavelength', 'amplitude', 'period', 'alpha'}


def _create_lhs_starts(
    given_params: tuple[WaveParams, ...],
    intervals: dict[str, tuple[float, float]],
    num_starts: int,
    seed: int | None = None,
) -> list[tuple[WaveParams, ...]]:
    """
    Create starting points with a Latin hypercube over every (subwave, parameter) pair in intervals.

    The first start is always the given parameters unchanged (baseline = single start).
    For the other starts each parameter p of each subwave j is sampled from given_params[j][p] + intervals[p].

    Args:
        given_params (tuple[WaveParams, ...]): The given (possibly perturbed) wave parameters
        intervals (dict[str, tuple[float, float]]): Parameter name -> (low, high) offset relative to the given value, in the parameter's own units
        num_starts (int): Total number of starts including the baseline
        seed (int | None): Seed for the Latin hypercube

    Returns:
        list[tuple[WaveParams, ...]]: One params tuple per start, baseline first
    """
    starts = [given_params]
    if num_starts <= 1 or not intervals:
        return starts

    dims = [(j, p) for j in range(len(given_params)) for p in intervals]
    sample = qmc.LatinHypercube(d=len(dims), seed=seed).random(num_starts - 1)
    lows = [float(given_params[j][p]) + intervals[p][0] for j, p in dims]  # type: ignore
    highs = [float(given_params[j][p]) + intervals[p][1] for j, p in dims]  # type: ignore
    sample = qmc.scale(sample, lows, highs)

    for row in sample:
        start = given_params
        for (j, p), value in zip(dims, row):
            start = _set_single_wave_parameter(start, j, p, max(float(value), 1e-3) if p in POSITIVE_PARAMS else float(value))
        starts.append(start)
    return starts
