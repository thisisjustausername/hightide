"""
Wave phase Predictor module.
============================

Model phase for wave with given parameters and unknown parameter phase.
"""
import json
import os
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor
from torch.nn import Parameter

import src.parameters as params
import src.robustness_test.monte_carlo.parameters as local_params
from datasets import Dataset
from src.dataset.generate_wave import (
    SuperWave,
    WaveParams,
    wave_series_to_imgs,
)


class PhasePredictor:
    """
    A class to predict the phase of a wave given its (approximate) parameters and a loss function.

    Attributes:
        original_wave (SuperWave): The original wave to predict phases for.
        wave (SuperWave): The wave to use for optimization (approximated or original).
        wave_without_phase (tuple[dict[str, Tensor], ...]): Wave parameters without the phase parameter.
        original_phases (Tensor): The original phases of the wave.

        initial_phases (Tensor | None): Initial phases for optimization. If None, initialized to zeros.
        trainable_params (dict[str, Parameter]): Dictionary of trainable parameters, including phase and any additional optimized parameters.

        optimizer (torch.optim.Optimizer): The optimizer used for phase optimization.
        learning_rate (float): Learning rate for the optimizer.
        loss_func (Callable[[Tensor, Tensor], Tensor]): The loss function to use for optimization.
        factor (Tensor): A factor to multiply the loss by. Defaults to 1.0 if not provided.
        patience (int | None): Number of steps to wait for improvement before stopping early. If None, early stopping is disabled.
        improvement_threshold (float): The threshold for improvement in the loss function.
        loss_stop (float | None): Stopping training when loss reaches loss_stop. If None, no loss_stop is used.

        excluded (set[str]): Set of parameter keys that are optimized in addition to phase.
        timesteps (int): Number of time steps in the wave.
        img_shape (tuple[int, int]): Shape of the wave images.

        losses (list[float]): List of loss values during optimization.
        used_early_stopping (None): Whether and if so which early stopping method was used during optimization.
        checkpoints (list[dict]): List of checkpoints containing loss, phases, and trainable parameters during optimization.

        device (torch.device | None): The device to use for computation. If None, the default device is used.
    """
    def __init__(
        self,
        original_wave: SuperWave,
        loss_func: Callable[[Tensor, Tensor], Tensor],
        factor: Tensor | None = None,
        approximated_wave: SuperWave | None = None,
        initial_phases: Tensor | None = None,
        learning_rate: float = 10e-5,
        patience: int | None = None,
        loss_stop: float | None = None,
        return_best_state: bool = True,
        device: torch.device | None = None,
        improvement_threshold: float = 1e-6,
        optimize_additional: dict[str, float] | None = None,
    ):
        """
        Initialize the PhasePredictor with the original wave, loss function, and optimization parameters.

        Args:
            original_wave (SuperWave): The original wave to predict phases for.
            loss_func (Callable[[Tensor, Tensor], Tensor]): The loss function to use for optimization.
            factor (Tensor | None): A factor to multiply the loss by. If None, defaults to 1.0. Tensor needs to be a scalar.
            approximated_wave (SuperWave | None): An approximated wave to use the parameters from for optimization. If None, the original wave is used.
            initial_phases (Tensor | None): Initial phases for optimization. If None, initialized to zeros.
            learning_rate (float): Learning rate for the optimizer.
            patience (int | None): Number of steps to wait for improvement before stopping early. If None, early stopping is disabled.
            loss_stop (float | None): Stopping training when loss reaches loss_stop. If None, no loss_stop is used.
            return_best_state (bool): Whether to return the best state found during optimization. If False, returns the final state.
            device (torch.device | None): The device to use for computation. If None, the default device is used.
            improvement_threshold (float): The threshold for improvement in the loss function.
            optimize_additional (dict[str, float] | None): Additional parameters to optimize. If None, no additional parameters are optimized. Floats are the learning rates.
        """
        valid_keys = set(WaveParams.__annotations__.keys()).difference(local_params.TRULY_GLOBAL_PARAMS.keys())
        if optimize_additional is not None and set(optimize_additional.keys()).difference(valid_keys):
            raise ValueError(f"optimize_additional must only contain keys: {valid_keys}. Hence, invalid keys are: {set(optimize_additional.keys()).difference(valid_keys)}")
        optimize_additional = dict(optimize_additional) if optimize_additional is not None else {} # copy to not mutate the caller's dict
        optimize_additional['phase'] = learning_rate

        self.excluded = optimize_additional.keys()

        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.original_wave = original_wave
        self.wave = approximated_wave if approximated_wave is not None else original_wave

        self.timesteps = self.original_wave.wave_img.shape[0]
        self.img_shape: tuple[int, int] = self.original_wave.wave_img.shape[1:] # type: ignore
        self.wave_without_phase = tuple({k: v for k, v in wave.items() if k not in self.excluded} for wave in self.wave.params) # use approx, and if that doesn't exist then use orig. wave
        self.patience = patience
        self.improvement_threshold = improvement_threshold
        self.loss_stop = loss_stop
        self.loss_func = loss_func
        num_waves = len(self.wave.params)
        self.factor = factor if factor is not None else torch.tensor(5 / num_waves, device=self.device, dtype=torch.float32)
        self.original_phases = torch.tensor([wave.get('phase', torch.nan) for wave in self.original_wave.params], dtype=torch.float32)
        self.return_best_state = return_best_state

        self.losses = []
        self.used_early_stopping = None
        self.checkpoints = []


        if initial_phases is not None and len(initial_phases) != len(self.original_wave.params):
            raise ValueError(f"Length of initial_phases ({len(initial_phases)}) must match the number of waves ({len(self.original_wave.params)}).")

        initial_phases = initial_phases if initial_phases is not None else torch.zeros(len(self.original_wave.params), dtype=torch.float32)
        # self.phases = Parameter(initial_phases.to(device=self.device, dtype=torch.float32))
        self.trainable_params = {key: Parameter(torch.tensor([wave.get(key, torch.nan) for wave in self.wave.params], dtype=torch.float32, device=self.device)) for key in self.excluded}
        self.trainable_params['phase'] = Parameter(initial_phases.to(device=self.device, dtype=torch.float32))
        self.optimizer = torch.optim.Adam(
            [{'params': [p], 'lr': optimize_additional[k]} for k, p in self.trainable_params.items()]
        )
        self.best_step = -1


    @property
    def phases(self) -> Parameter:
        """
        Get the phase parameter as a torch.nn.Parameter.

        Returns:
            Parameter: The phase parameter.
        """
        return self.trainable_params['phase']

    def generate_super_wave(self, phases: Tensor) -> SuperWave:
        """
        Generate a wave for the specified phase and the other parameters from the approximated wave in case it exist otherwise from the original wave.

        Args:
            phases (Tensor): The phases parameter to generate the wave.
        Returns:
            Tensor: The generated wave as a tensor.
        """
        trainable = self.trainable_params | {'phase': phases}
        return SuperWave(
            wave_params=tuple(
                WaveParams(**(wp | {k: t[j] for k, t in trainable.items()})) # type: ignore
                for j, wp in enumerate(self.wave_without_phase)
            ), # type: ignore
            time_steps=self.timesteps,
            image_shape=self.img_shape,
            device=self.device
        )

    @property
    def predicted_wave(self) -> SuperWave:
        """
        Generate a wave using the optimized phase parameters and the parameters of the approximated wave if it exists otherwise the parameters of the original wave.

        Returns:
            SuperWave: The predicted wave as a SuperWave object.
        """
        return self.generate_super_wave(self.phases.detach())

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
        return self.factor * self.loss_func(self.generate_super_wave(phases).wave_img, self.original_wave.wave_img) # type: ignore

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

    def _checkpoint(self, step: int) -> None:
        """
        Save the loss, phases and all trainable parameters after the given amount of optimization steps to self.checkpoints.

        Args:
            step (int): Number of optimization steps done so far.
        """
        with torch.no_grad():
            loss = self.loss(self.phases).item()
        self.checkpoints.append({
            'step': step,
            'loss': loss,
            # copy, since on cpu .numpy() shares memory with the parameter, which the optimizer updates in place
            'phases': self.phases.detach().cpu().numpy().copy(),
            'trainable_params': {k: t.detach().cpu().numpy().copy() for k, t in self.trainable_params.items()},
        })

    def fit(self, steps: int = 200, verbose: bool = True, checkpoint_every: int | None = None) -> tuple[np.ndarray, bool]:
        """
        Fit the model to the target wave by optimizing the phase parameter.

        Args:
            steps (int): Number of optimization steps to perform.
            verbose (bool): Whether to print information during fitting.
            checkpoint_every (int | None): If set, save loss and phases after every checkpoint_every steps to self.checkpoints.
                On early stopping the final state is saved as the last checkpoint.
        Returns:
            tuple[np.ndarray, bool]: The optimized phase values after fitting and whether early stopping was actively used.
        """
        self.used_early_stopping = None
        self.losses = []
        self.checkpoints = []
        best_loss = torch.inf
        best_params = None
        early_stopping = False
        for i in range(steps):
            if self.return_best_state:
                pre_step = {k: p.detach().clone() for k, p in self.trainable_params.items()} # run before self.backpropagate()
            loss = self.backpropagate()
            self.losses.append(loss.item())
            if self.return_best_state and loss <= best_loss:
                best_loss, best_params, self.best_step = loss, pre_step, i # type: ignore
            if checkpoint_every is not None and (i + 1) % checkpoint_every == 0:
                self._checkpoint(i + 1)
            # TODO: compute patience cheaper maybe
            if self.loss_stop is not None and loss.item() <= self.loss_stop:
                if verbose: print(f'Early stopping at step {i} with loss {loss.item():.6e} (loss_stop={self.loss_stop})')
                early_stopping = True
                self.used_early_stopping = 'loss_stop'
                if checkpoint_every is not None and (i + 1) % checkpoint_every != 0:
                    self._checkpoint(i + 1)
                break
            # NOTE: could be computed more efficiently
            if self.patience is not None and len(self.losses) > self.patience and min(self.losses[-self.patience:]) > min(self.losses[:-self.patience]) - self.improvement_threshold:
                    if verbose: print(f'Early stopping at step {i} with loss {loss.item():.6e}')
                    early_stopping = True
                    self.used_early_stopping = 'patience'
                    if checkpoint_every is not None and (i + 1) % checkpoint_every != 0:
                        self._checkpoint(i + 1)
                    break
            if i % 10 == 0 and verbose:
                print(f'Step {i:<5} | Loss = {loss.item():<10.6e} | Phases = {self.phases.detach().cpu().numpy().tolist()}')
        if best_params is not None: # also catches self.return_best_state == False, since then best_params is never set
            with torch.no_grad():
                for k, p in self.trainable_params.items():
                    p.copy_(best_params[k])
            if verbose:
                print(f'Best loss {best_loss.item():.6e} at step {self.best_step}') # type: ignore
        return self.phases.detach().cpu().numpy().copy(), early_stopping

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
        return self.wave_params_for(self.phases.detach().cpu().numpy())

    def wave_params_for(self, phases: np.ndarray, trainable_params: dict[str, np.ndarray] | None = None) -> tuple[WaveParams, ...]:
        """
        Get the wave parameters of the approximated wave with the given phases and trainable parameters.

        Args:
            phases (np.ndarray): The phases to insert into the wave parameters.
            trainable_params (dict[str, np.ndarray] | None): Values of the additionally optimized parameters (e.g. from a checkpoint). If None, the current values are used.
        Returns:
            tuple[WaveParams, ...]: The wave parameters with the given phases and trainable parameters.
        """
        if trainable_params is None:
            trainable_params = {k: t.detach().cpu().numpy() for k, t in self.trainable_params.items()}
        values = trainable_params | {'phase': phases}
        return tuple(
            WaveParams(**(wp | {k: float(v[j]) for k, v in values.items()})) # type: ignore
            for j, wp in enumerate(self.wave_without_phase)
        ) # type: ignore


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
        wave_params = tuple(WaveParams(**(p | set_global_params)) for p in raw_params)
    else:
        wave_params = tuple(WaveParams(**{k: v for k, v in p.items()}) for p in raw_params)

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


def prediction_from_dataset(
    item: int,
    # time_steps: int = 7,
    # image_shape: tuple[int, int] = (256, 256),
    loss_func: Callable[[Tensor, Tensor], Tensor] | None = None,
    learning_rate: float = 10e-3,
    patience: int | None = 30,
    improvement_threshold: float = 1e-6,
    loss_stop: float | None = 1e-3,
    steps: int = 1500,
    device: torch.device | None = None,
    verbose: bool = True,
    dataset_folder: str = 'wave_dataset_2',
    batch_size: int = 1000,
):
    """
    Perform a prediction on a sample from the dataset.

    Args:
        item: The index of the sample to predict.
        time_steps: The number of time steps in the wave.
        image_shape: The shape of the image.
        loss_func: The loss function to use.
        learning_rate: The learning rate for the optimizer.
        patience: The number of epochs to wait before stopping early.
        improvement_threshold: The minimum improvement required to continue training.
        loss_stop: The loss value at which to stop training.
        steps: The number of steps to train for.
        device: The device to use for training.
        verbose: Whether to print progress information.
        dataset_folder: The folder containing the dataset.
        batch_size: The size of each batch.

    Returns:
        A dictionary containing the results of the prediction.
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
        loss_stop=loss_stop,
        improvement_threshold=improvement_threshold,
        device=device
    )

    wave_predictor.fit(steps=steps, verbose=verbose)

    with torch.no_grad():
        final_loss = wave_predictor.loss(wave_predictor.phases).item() # recompute, since not done after last step of optimizer
        diff = wave_predictor.difference().cpu()
        pred_wave = wave_predictor.generate_super_wave(wave_predictor.phases).wave_img.cpu() # type: ignore

    # Compute actual steps taken (may be less with early stopping)
    losses = wave_predictor.losses
    actual_steps = len(losses)

    if verbose:
        print(f'Difference in wave phases: {wave_predictor.phases.detach().cpu().numpy() - wave_predictor.original_phases.detach().cpu().numpy()}')

    result = {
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
        'improvement_threshold': improvement_threshold,
        'loss_stop': loss_stop,
        'factor': wave_predictor.factor.item(),
        'steps': steps,
        'actual_steps': actual_steps,
        'number_of_waves': len(super_wave.params),
        'sample_index': item,
        'losses': losses,
        'diff': diff,
        'pred_wave': pred_wave,
        'original_wave': super_wave.wave_img.cpu(), # type: ignore
        'early_stopping': wave_predictor.used_early_stopping
    }
    if wave_predictor.return_best_state:
        result['best_step'] = wave_predictor.best_step
    return result

def visualize_prediction_results(result: dict, save_path: str) -> None:
    """
    Visualize the prediction results by saving the difference images, predicted wave images, and loss plot.

    Args:
        result (dict): The result dictionary from prediction_from_dataset.
        save_path (str): The path to save the visualizations.
    """
    os.makedirs(save_path, exist_ok=True)

    # Save the difference between waves and predicted waves
    imgs = wave_series_to_imgs(
        result['diff'],
        scale='cut',
        match_range=(torch.min(result['original_wave']), torch.max(result['original_wave'])), # type: ignore
        coloured=True
    )
    os.makedirs(os.path.join(save_path, 'diffs'), exist_ok=True)
    for index, i in enumerate(imgs):
        i.save(os.path.join(save_path, 'diffs', f'{index}.png'))

    # Save the predicted waves
    imgs = wave_series_to_imgs(result['pred_wave'], scale='normalize', match_range=None)
    os.makedirs(os.path.join(save_path, 'predicted'), exist_ok=True)
    for index, i in enumerate(imgs):
        i.save(os.path.join(save_path, 'predicted', f'{index}.png'))

    # Plot the loss over iterations
    plt.plot(losses := result['losses'])
    if result.get('early_stopping'):
        plt.scatter(len(losses) - 1, losses[-1], color='red', zorder=3, label='Early stop')
        plt.legend()
    if result.get('best_step') is not None:
        plt.scatter(result['best_step'], losses[result['best_step']], color='green', marker='x', zorder=3, label='Best step')
        plt.legend()
    plt.title('Loss over iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.savefig(os.path.join(save_path, 'loss.png'), dpi=200, bbox_inches='tight')
    plt.close()

    # save raw data
    with open(os.path.join(save_path, 'results.json'), 'w') as f:
        json.dump(
            {k: v for k, v in result.items() if k not in ['diff', 'pred_wave', 'original_wave']}, f, indent=4
        )


def prediction_pipeline(
    item: int,
    time_steps: int = 7,
    image_shape: tuple[int, int] = (256, 256),
    loss_func: Callable[[Tensor, Tensor], Tensor] | None = None,
    learning_rate: float = 10e-3,
    patience: int | None = 30,
    improvement_threshold: float = 1e-6,
    loss_stop: float | None = 1e-3,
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
        patience (int | None): The number of steps to wait for improvement before stopping early.
        improvement_threshold (float): The minimum improvement in loss required to continue optimization.
        loss_stop (float | None): Stopping training when loss reaches loss_stop. If None, no loss_stop is used.
        steps (int): The maximum number of optimization steps to perform.
        device (torch.device | None): The device to use for computation. If None, the default device is used.
        verbose (bool): Whether to print information during the prediction process.
        dataset_format (str): Dataset format - 'new' for batch-based HF format, 'old' for pickle-based.
        dataset_folder (str): Folder name for new format datasets.
        batch_size (int): Batch size for new format (used to compute batch index from item).
    """

    # Determine save path based on format
    batch_index = item // batch_size
    base_path = os.path.join(params.dataset_base_path, dataset_folder, f'batch_{batch_index}', f'sample_{item}', 'phase_pred')
    os.makedirs(base_path, exist_ok=True)

    result = prediction_from_dataset(
        item=item,
        loss_func=loss_func,
        learning_rate=learning_rate,
        patience=patience,
        improvement_threshold=improvement_threshold,
        loss_stop=loss_stop,
        steps=steps,
        device=device,
        verbose=verbose,
        dataset_folder=dataset_folder,
        batch_size=batch_size
    )

    diff = result.pop('diff')
    pred_wave = result.pop('pred_wave')
    original_wave = result.pop('original_wave')  # remove original wave from result to save space

    # TODO: add amount of actually done steps (e.g. less with early stopping raised)
    with open(os.path.join(base_path, 'results.json'), 'w') as f:
        json.dump(
            result, f, indent=4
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
    imgs = wave_series_to_imgs(original_wave, scale='normalize', match_range=None)
    os.makedirs(os.path.join(base_path, 'original'), exist_ok=True)
    for index, i in enumerate(imgs):
        i.save(os.path.join(base_path, 'original', f'{index}.png'))
    # Plot the loss over iterations

    plt.plot(result['losses'])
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
    def mse(pred: Tensor, true: Tensor):
        '''
        ((pred - true) ** 2).mean()
        '''
        return ((pred - true) ** 2).mean()

    # Use new batch-based dataset format
    BATCH_SIZE = 1000
    samples_amount = 200  # test with first 100 samples (first batch)

    dataset = 'wave_dataset_2'
    results = []
    for i in tqdm(range(samples_amount), desc='Predicting wave phases'):
        result = prediction_from_dataset(
            item=i,
            # time_steps=7,
            # image_shape=(256, 256),
            loss_func=mse,
            learning_rate=0.3,
            patience=50,
            improvement_threshold=1e-5, # being ignored
            loss_stop=0.0001,
            steps=600,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
            verbose=False,
            dataset_folder=dataset,
            batch_size=BATCH_SIZE
        )
        results.append(result)
        visualize_prediction_results(result, save_path=os.path.join(params.dataset_base_path, 'visualizations', dataset, f'batch_{i // BATCH_SIZE}_sample_{i}'))

'''
    with open(os.path.join(params.dataset_base_path, 'visualizations', dataset, 'results.json'), 'w') as f:
        json.dump(
            [{k: v  if k not in ['diff', 'pred_wave', 'original_wave'] else v.numpy().tolist() for k, v in r.items()} for r in results], f, indent=4
        )
'''
