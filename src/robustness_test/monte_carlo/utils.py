

from collections.abc import Callable

import numpy as np
import torch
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
