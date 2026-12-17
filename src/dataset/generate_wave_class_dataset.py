import numpy as np
import torch

from src import image_size
from src.dataset import generate_dataset
from src.dataset.generate_dataset import WaveGenerator, run_pipeline

varying_parameters = {
    'amplitude': (
        (2, 5), # [2, 5)
        (7, 10) # [7, 10)
    ),
    'wavelength': (
        (5, 15), # [5, 15)
        (20, 30) # [20, 30)
    ),
    'period': (
        (5, 13), # [5, 15)
        (17, 25) # [20, 30)
    )
}

wave_generator_config = {
    'resolution_px_per_km': 2,
    'resolution_seconds_per_time_step': 30,
    'angle': (0, 360), # 180 would be sufficient
    'wavelength': None,
    'amplitude': None,
    'phase': (0, 2 * np.pi),
    'period': None,
    'alpha': 1, # 0.5 would only scale to 1 but keep rest unchanged, though does change clipping !!!
    'num_waves': 2, # randint is uniformly distributed, too
    'time_steps': 7,
    'img_shape': image_size,
    'to_cpu': True,
    'to_numpy': True
}

namespacing = ['small', 'big']

# override create_wave_generator
def create_wave_generator(
resolution_px_per_km: int,
resolution_seconds_per_time_step: int,
angle: tuple[int, int],
wavelength: tuple[tuple[int, int], tuple[int, int]], # range for small and for big wave
amplitude: tuple[tuple[int, int], tuple[int, int]], # range for small and for big wave
phase: tuple[int, int],
period: tuple[tuple[int, int], tuple[int, int]], # range for small and for big wave
alpha: float,
num_waves: int,
time_steps: int,
img_shape: tuple[int, int],
to_cpu: bool,
to_numpy: bool,
device: torch.device | None = None
):
    return WaveGenerator(
        resolution_px_per_km = resolution_px_per_km,
        resolution_seconds_per_time_step = resolution_seconds_per_time_step,
        angle = lambda *args : np.random.uniform(*angle), # allow, but ignore args
        # x either 0 or 1 indicating whether it should be a big or a small wave
        wavelength = lambda x : np.random.uniform(*wavelength[x]), # type: ignore
        # x either 0 or 1 indicating whether it should be a big or a small wave
        amplitude = lambda x : np.random.uniform(*amplitude[x]), # type: ignore
        phase = lambda *args : np.random.uniform(*phase), # allow, but ignore args
        # x either 0 or 1 indicating whether it should be a big or a small wave
        period = lambda x : np.random.uniform(*period[x]), # type: ignore
        alpha = alpha,
        num_waves = num_waves,
        time_steps = time_steps,
        img_shape = img_shape,
        to_cpu = to_cpu,
        to_numpy = to_numpy,
        device = device
    )

generate_dataset.create_wave_generator = create_wave_generator

pairs = [
    (i, j)
    for i in range(2)
    for j in range(2)
    if i <= j # equal to first > second
]


# NOTE: __main__ check necessary as multiprocessing reimports it and would run it again
if __name__ == '__main__':
    # TODO: check hypothesis: if big waves are small enough (small, small) should be equally good compared to (big, big)
    for first, second in pairs:
        for k in varying_parameters:
            wave_generator_config[k] = (varying_parameters[k][first], varying_parameters[k][second]) # can select wave combinations (small, small), (big, small), (big, big)

        print(f'{namespacing[first]}-{namespacing[second]}')
        run_pipeline(
            num_samples=10_000,
            batch_size=1000,
            wave_generator_config=wave_generator_config,
            folder_name=f'wave_dataset_small_big/{namespacing[first]}_{namespacing[second]}',
            base_seed=None
        )
