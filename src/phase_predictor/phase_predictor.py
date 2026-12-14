"""
Wave phase Predictor module.
============================

Model phase for wave with given parameters and unknown parameter phase.
"""
import json
import os
import pickle
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.nn import Parameter

import src.parameters as params
from datasets import Dataset
from src.dataset.generate_wave import SuperWave, WaveParams, wave_series_to_imgs


class PhasePredictor:
    """
    A class to predict the phase of a wave given its (approximate) parameters and a loss function.

    Attributes:
        original_wave (SuperWave): The original wave to predict phases for.
        loss_func (Callable[[Tensor, Tensor], Tensor]): The loss function to use for optimization.
        initial_phases (Tensor | None): Initial phases for optimization. If None, initialized to zeros.
        learning_rate (float): Learning rate for the optimizer.
        early_stopping (int | None): Number of steps to wait for improvement before stopping early. If None, early stopping is disabled.
        device (torch.device | None): The device to use for computation. If None, the default device is used.
    """
    def __init__(
        self,
        original_wave: SuperWave,
        loss_func: Callable[[Tensor, Tensor], Tensor],
        approximated_wave: SuperWave | None = None,
        initial_phases: Tensor | None = None,
        learning_rate: float = 10e-5,
        patience: int | None = None,
        device: torch.device | None = None,
        improvement_threshold: float = 1e-6
    ):
        """
        Initialize the PhasePredictor with the original wave, loss function, and optimization parameters.

        Args:
            original_wave (SuperWave): The original wave to predict phases for.
            loss_func (Callable[[Tensor, Tensor], Tensor]): The loss function to use for optimization.
            approximated_wave (SuperWave | None): An approximated wave to use the parameters from for optimization. If None, the original wave is used.
            initial_phases (Tensor | None): Initial phases for optimization. If None, initialized to zeros.
            learning_rate (float): Learning rate for the optimizer.
            patience (int | None): Number of steps to wait for improvement before stopping early. If None, early stopping is disabled.
            device (torch.device | None): The device to use for computation. If None, the default device is used.
        """

        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.original_wave = original_wave
        self.wave = approximated_wave if approximated_wave is not None else original_wave

        self.timesteps = self.original_wave.wave_img.shape[0]
        self.img_shape: tuple[int, int] = self.original_wave.wave_img.shape[1:] # type: ignore
        self.wave_without_phase = tuple({k: v for k, v in wave.items() if k != 'phase'} for wave in self.wave.params) # use approx, and if that doesn't exist then use orig. wave
        self.patience = patience
        self.improvement_threshold = improvement_threshold
        self.losses = []
        self.loss_func = loss_func
        self.original_phases = torch.tensor([wave.get('phase', torch.nan) for wave in self.original_wave.params], dtype=torch.float32)


        if initial_phases is not None and len(initial_phases) != len(self.original_wave.params):
            raise ValueError(f"Length of initial_phases ({len(initial_phases)}) must match the number of waves ({len(self.original_wave.params)}).")

        initial_phases = initial_phases if initial_phases is not None else torch.zeros(len(self.original_wave.params), dtype=torch.float32)
        self.phases = Parameter(initial_phases.to(device=self.device, dtype=torch.float32))
        self.optimizer = torch.optim.Adam([self.phases], lr=learning_rate)


    def generate_super_wave(self, phases: Tensor) -> SuperWave:
        """
        Generate a wave for the specified phase and the other parameters from the approximated wave in case it exist otherwise from the original wave.

        Args:
            phases (Tensor): The phases parameter to generate the wave.
        Returns:
            Tensor: The generated wave as a tensor.
        """
        return SuperWave(
            wave_params=tuple(WaveParams(wp | {'phase': p}) for wp, p in zip(self.wave_without_phase, phases)), # type: ignore
            time_steps=self.timesteps,
            image_shape=self.img_shape,
            device=self.device
        )

    def difference(self) -> Tensor:
        """
        Compute the difference as image between the target wave and the generated wave with the given phase.

        Arg:
            phases (Tensor): The phase parameters to evaluate the difference.
        Returns:
            Tensor: The computed difference as image.
        """
        return self.original_wave.wave_img - self.generate_super_wave(self.phases).wave_img # type: ignore

    def loss(self, phases: Tensor | Parameter) -> Tensor:
        """
        Compute the loss between the target wave and the generated wave with the given phase.

        Args:
            phases (Tensor | Parameter): The phase parameters to evaluate the loss.
        Returns:
            Tensor: The computed loss value.
        """
        return self.loss_func(self.generate_super_wave(phases).wave_img, self.original_wave.wave_img) # type: ignore

    def backpropagate(self) -> Tensor:
        """
        Perform a single optimization step to update the phase parameter.

        Returns:
            Tensor: The computed loss value after the optimization step.
        """
        self.optimizer.zero_grad()
        loss = self.loss(self.phases)
        loss.backward()
        self.optimizer.step()
        return loss

    def fit(self, steps: int = 200, verbose: bool = True) -> tuple[np.ndarray, bool]:
        """
        Fit the model to the target wave by optimizing the phase parameter.

        Args:
            steps (int): Number of optimization steps to perform.
            verbose (bool): Whether to print information during fitting.
        Returns:
            float: The optimized phase value after fitting.
        """
        self.losses = []
        early_stopping = False
        for i in range(steps):
            loss = self.backpropagate()
            self.losses.append(loss.item())
            # TODO: compute patience cheaper maybe
            if self.patience is not None and len(self.losses) > self.patience and min(self.losses[-self.patience:]) > min(self.losses[:-self.patience]) - self.improvement_threshold:
                    if verbose: print(f'Early stopping at step {i} with loss {loss.item():.6e}')
                    early_stopping = True
                    break
            if i % 10 == 0 and verbose:
                print(f'Step {i:<5} | Loss = {loss.item():<10.6e} | Phases = {self.phases.detach().cpu().numpy().tolist()}')
        return self.phases.detach().cpu().numpy(), early_stopping

    def generate_predicted_wave(self) -> SuperWave:
        """
        Generate a wave using the optimized phase parameters and the parameters of the approximated wave if it exists otherwise the parameters of the original wave.

        Returns:
            SuperWave: The predicted wave as a SuperWave object.
        """
        return self.generate_super_wave(self.phases.detach())

    @property
    def predicted_wave_params(self) -> tuple[WaveParams, ...]:
        """
        Get the predicted wave parameters as a tuple of WaveParams objects.

        Returns:
            tuple[WaveParams, ...]: The predicted wave parameters.
        """
        return tuple(WaveParams(**(wp | {'phase': float(p)})) for wp, p in zip(self.wave_without_phase, self.phases.detach().cpu().numpy())) # type: ignore


def load_sample(
    dataset_folder: str,
    batch_size: int,
    item: int,
    device: torch.device | None = None,
    set_global_params: dict[str, int | tuple[int, int] | float] | None = None
) -> tuple[SuperWave, tuple[WaveParams, ...]]:
    """
    Load a single sample from the new batch-based HuggingFace dataset format.

    The new format stores samples in batches: datasets/<folder>/batch_<N>/
    where batch N contains samples at indices [N*batch_size : (N+1)*batch_size).
    Each batch is a HuggingFace Dataset saved via save_to_disk().

    Args:
        dataset_folder (str): Name of the dataset folder (e.g. 'wave_dataset_2')
        batch_size (int): Number of samples per batch
        item (int): Global sample index
        device (torch.device | None): Device to load the tensor on
        set_global_params (dict[str, int | tuple[int, int] | float]): Optional dictionary to override global parameters for the loaded sample. Allowed keys are:
    Raises:
        ValueError: If set_global_params contains keys other than the allowed ones.
    Returns:
        Tuple of (SuperWave, tuple of WaveParams)
    """
    if set_global_params is not None and any(i not in ['resolution_px_per_km', 'resolution_seconds_per_time_step', 'img_shape', 'timestep', 'alpha'] for i in set_global_params):
            raise ValueError(f"set_global_params must only contain keys: 'resolution_px_per_km', 'resolution_seconds_per_time_step', 'img_shape', 'timestep', 'alpha'. Got: {set_global_params.keys()}")

    batch_index = item // batch_size
    row_index = item % batch_size
    batch_path = os.path.join(params.dataset_base_path, dataset_folder, f'batch_{batch_index}')

    dataset: Dataset = Dataset.load_from_disk(batch_path)
    sample = dataset[row_index]

    # Extract wave_img tensor
    wave_img = torch.tensor(sample['wave_img'], dtype=torch.float32, device=device)

    # Extract params: new format stores as list of dicts (no timestep/img_shape)
    raw_params = sample['params']
    # explicit check uses single check only
    if set_global_params is not None:
        wave_params = tuple(WaveParams(**(p | set_global_params)) for p in raw_params) # type: ignore
    else:
        wave_params = tuple(WaveParams(**{k: v for k, v in p.items()}) for p in raw_params) # type: ignore

    time_steps: int = int(sample['time_steps'])
    image_shape: tuple[int, int] = tuple(int(x) for x in sample['image_shape']) # type: ignore

    # Build SuperWave with the loaded tensor
    super_wave = SuperWave(
        wave_params=wave_params,
        time_steps=time_steps,
        image_shape=image_shape,
        device=device
    )
    # Replace the regenerated wave_img with the one from disk
    # TODO: maybe remove as it is being generated from SuperWave class already
    super_wave.wave_img = wave_img

    return super_wave, wave_params


def prediction_pipeline(
    item: int,
    time_steps: int = 7,
    image_shape: tuple[int, int] = (256, 256),
    loss_func: Callable[[Tensor, Tensor], Tensor] | None = None,
    learning_rate: float = 10e-3,
    patience: int = 30,
    improvement_threshold: float = 1e-6,
    steps: int = 1500,
    device: torch.device | None = None,
    verbose: bool = True,
    dataset_folder: str = 'wave_dataset_2',
    batch_size: int = 1000,
) -> None:
    """
    Pipeline to predict and save the phases of a wave given its parameters.

    Args:
        item (int): The index of the wave item in the dataset.
        time_steps (int): The number of time steps for the wave.
        image_shape (tuple[int, int]): The shape of the wave images.
        loss_func (Callable[[Tensor, Tensor], Tensor] | None): The loss function to use for optimization. If None, mean squared error is used.
        learning_rate (float): The learning rate for the optimizer.
        patience (int): The number of steps to wait for improvement before stopping early.
        improvement_threshold (float): The minimum improvement in loss required to continue optimization.
        steps (int): The maximum number of optimization steps to perform.
        device (torch.device | None): The device to use for computation. If None, the default device is used.
        verbose (bool): Whether to print information during the prediction process.
        dataset_format (str): Dataset format - 'new' for batch-based HF format, 'old' for pickle-based.
        dataset_folder (str): Folder name for new format datasets.
        batch_size (int): Batch size for new format (used to compute batch index from item).
    """

    device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if loss_func is None:
        def mse(pred, true):
            '''
            ((pred - true) ** 2).mean()
            '''
            return ((pred - true) ** 2).mean()
        loss_func = mse

    # Load sample from the appropriate dataset format
    super_wave, _ = load_sample(
        item=item,
        device=device,
        dataset_folder=dataset_folder,
        batch_size=batch_size
    )

    # Override time_steps and image_shape from loaded data if they differ
    actual_time_steps = super_wave.time_steps
    actual_image_shape = super_wave.image_shape

    initial_phases = torch.full((len(super_wave.params),), 0.0, dtype=torch.float64)

    wave_predictor = PhasePredictor(
        original_wave=super_wave,
        loss_func=loss_func,
        initial_phases=initial_phases,
        learning_rate=learning_rate,
        patience=patience,
        improvement_threshold=improvement_threshold,
        device=device
    )

    wave_predictor.fit(steps=steps, verbose=verbose)

    if verbose:
        print(f'Difference in wave phases: {wave_predictor.phases.detach().cpu().numpy() - wave_predictor.original_phases.detach().cpu().numpy()}')

    # Determine save path based on format
    batch_index = item // batch_size
    base_path = os.path.join(params.dataset_base_path, dataset_folder, f'batch_{batch_index}', f'sample_{item}', 'phase_pred')
    os.makedirs(base_path, exist_ok=True)

    # save the results
    with open(os.path.join(base_path, 'predicted_params.pkl'), 'wb') as f:
        pickle.dump(
            tuple(
                WaveParams(**(wp | {'phase': float(p)})) for wp, p in zip(wave_predictor.wave_without_phase, wave_predictor.phases.detach().cpu().numpy()) # type: ignore
            ), f
        )

    with torch.no_grad():
        final_loss = wave_predictor.loss(wave_predictor.phases).item() # recompute, since not done after last step of optimizer
        diff = wave_predictor.difference().cpu()
        pred_wave = wave_predictor.generate_super_wave(wave_predictor.phases).wave_img.cpu() # type: ignore

    # Compute actual steps taken (may be less with early stopping)
    actual_steps = len(wave_predictor.losses)

    # TODO: add amount of actually done steps (e.g. less with early stopping raised)
    with open(os.path.join(base_path, 'results.json'), 'w') as f:
        json.dump(
            {
                'phases': wave_predictor.phases.detach().cpu().numpy().tolist(),
                'original_phases': wave_predictor.original_phases.numpy().tolist(),
                'loss': final_loss,
                'loss_func_name': wave_predictor.loss_func.__name__ if hasattr(wave_predictor.loss_func, '__name__') else str(wave_predictor.loss_func),
                'loss_func_doc': wd.strip() if hasattr(wave_predictor.loss_func, '__doc__') and (wd := wave_predictor.loss_func.__doc__) is not None else None,
                'initial_phases': initial_phases.detach().numpy().tolist(),
                'time_steps': actual_time_steps,
                'image_shape': list(actual_image_shape),
                'learning_rate': learning_rate,
                'patience': patience,
                'steps': steps,
                'actual_steps': actual_steps,
                'number_of_waves': len(super_wave.params),
                'sample_index': item,
                'losses': wave_predictor.losses,
            }, f, indent=4
        )

    # Save the difference between waves and predicted waves
    imgs = wave_series_to_imgs(diff, scale='normalize', match_range=None)
    os.makedirs(os.path.join(base_path, 'diffs'), exist_ok=True)
    for index, i in enumerate(imgs):
        i.save(os.path.join(base_path, 'diffs', f'{index}.png'))

    # Save the predicted waves
    imgs = wave_series_to_imgs(pred_wave, scale='normalize', match_range=None)
    os.makedirs(os.path.join(base_path, 'predicted'), exist_ok=True)
    for index, i in enumerate(imgs):
        i.save(os.path.join(base_path, 'predicted', f'{index}.png'))

    # Plot the loss over iterations

    plt.plot(wave_predictor.losses)
    plt.title('Loss over iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.savefig(os.path.join(base_path, 'loss.png'), dpi=200, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    # euclidean_chord_distance = lambda x_pred, x_true : ((torch.cos(x_pred) - torch.cos(x_true))**2 + (torch.sin(x_pred) - torch.sin(x_true))**2).mean()
    # geodesic_angular_loss = lambda x_pred, x_true : (torch.atan2(torch.sin(x_pred - x_true), torch.cos(x_pred - x_true))**2).mean()
    # mse = lambda pred, true: ((pred - true) ** 2).mean()

    from tqdm import tqdm

    # NOTE: give function a name, so that it can be saved in the results.json file.
    # NOTE: add code into docstring, so that it can be saved in the results.json file.
    def mse(pred, true):
        '''
        ((pred - true) ** 2).mean()
        '''
        return ((pred - true) ** 2).mean()

    # Use new batch-based dataset format
    BATCH_SIZE = 1000
    samples_amount = 100  # test with first 100 samples (first batch)

    for i in tqdm(range(samples_amount), desc='Predicting wave phases'):
        prediction_pipeline(
            item=i,
            time_steps=7,
            image_shape=(256, 256),
            loss_func=mse,
            learning_rate=10e-3,
            patience=30,
            improvement_threshold=1e-10,
            steps=2000,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
            verbose=True,
            dataset_folder='wave_dataset_2',
            batch_size=BATCH_SIZE
        )
