"""
Using multipe starting points for gradient descent to find the best phases for offset parameters.
"""

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from src.dataset.generate_wave import SuperWave, WaveParams, save
from src.phase_predictor.phase_predictor import PhasePredictor, load_sample


def mse(pred, true):
    '''
    ((pred - true) ** 2).mean()
    '''
    return ((pred - true) ** 2).mean()

# Use new batch-based dataset format
BATCH_SIZE = 1000
# samples_amount = 100  # test with first 100 samples (first batch)
sample = 878
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_folder = 'wave_dataset_2'
loss_func = mse

learning_rate = 1e-3
early_stopping = 30
steps = 800
verbose = False

super_wave, original_params = load_sample(
    item=sample,
    device=device,
    dataset_folder=dataset_folder,
    batch_size=BATCH_SIZE
)

perturbation_radius = {
    'angle': 10,
    'wavelength': 4,
    'amplitude': 1,
    # phase_radius =
    'period': 4,
}

def perturbate_wave(params: WaveParams, perturbation_radius: dict) -> WaveParams:
    perturbed_params = WaveParams(
        # NOTE: not completely symmetrical
        **{k: v if k not in perturbation_radius else np.random.uniform(v - perturbation_radius[k], v + perturbation_radius[k]) for k, v in params.items()}, # type: ignore
    )
    return perturbed_params

approx_wave = SuperWave(
    wave_params=tuple(perturbate_wave(i, perturbation_radius) for i in original_params),
    time_steps=super_wave.time_steps,
    image_shape=super_wave.image_shape
)

actual_time_steps = super_wave.time_steps
actual_image_shape = super_wave.image_shape

num_phases = len(super_wave.params)
starts = 10

initial_phases_list = [torch.full((num_phases,), 0.0, dtype=torch.float64)] + [torch.rand(num_phases).double() * (2 * torch.pi) for _ in range(starts - 1)]


phases_list = []
final_losses = []
diffs_list = []
pred_superwaves_list = []

'''
def worker(
    super_wave: SuperWave,
    approx_wave: SuperWave,
    initial_phases: Tensor,
    loss_func: Callable[[Tensor, Tensor], Tensor],
    learning_rate: float = 10e-3,
    early_stopping: int = 30,
    steps: int = 1200,
    device: torch.device | None = None
) -> tuple[float, Tensor, Tensor]:
    wave_predictor = PhasePredictor(
        original_wave=super_wave,
        approximated_wave=approx_wave,
        loss_func=loss_func,
        initial_phases=initial_phases,
        learning_rate=learning_rate,
        early_stopping=early_stopping,
        device=device
    )

    phases_list.append(wave_predictor.fit(steps=steps, verbose=verbose))

    with torch.no_grad():
        final_loss = wave_predictor.loss(wave_predictor.phases).item() # recompute, since not done after last step of optimizer
        diff = wave_predictor.difference().cpu()
        pred_superwave = wave_predictor.generate_super_wave(wave_predictor.phases).wave_img.cpu()
    return final_loss, diff, pred_superwave

# avoid supplying specific func params multiple times
run = partial(
    worker,
    super_wave=super_wave,
    approx_wave=approx_wave,
    loss_func=loss_func,
    learning_rate=learning_rate,
    early_stopping=early_stopping,
    steps=steps,
    device=device
)

ctx = mp.get_context('spawn')
with ctx.Pool(processes=min(8, starts)) as pool:

'''
for initial_phases in tqdm(initial_phases_list):
    wave_predictor = PhasePredictor(
        original_wave=super_wave,
        approximated_wave=approx_wave,
        loss_func=loss_func,
        initial_phases=initial_phases,
        learning_rate=learning_rate,
        early_stopping=early_stopping,
        device=device
    )

    phases_list.append(wave_predictor.fit(steps=steps, verbose=verbose))

    with torch.no_grad():
        final_losses.append(wave_predictor.loss(wave_predictor.phases).item()) # recompute, since not done after last step of optimizer
        diffs_list.append(wave_predictor.difference().cpu())
        pred_superwaves_list.append(wave_predictor.generate_super_wave(wave_predictor.phases).wave_img.cpu())




best_run = torch.argmin(Tensor(final_losses))
best_loss = final_losses[best_run]
best_superwave = pred_superwaves_list[best_run]
best_diff = diffs_list[best_run]


max_val, min_val = float(super_wave.wave_img.max()), float(super_wave.wave_img.min())

save(best_diff, 'results/', scale = 'cut', match_range=(min_val, max_val))
