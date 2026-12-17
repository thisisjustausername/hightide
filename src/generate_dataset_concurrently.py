raise DeprecationWarning("This file is deprecated. Use `src/generate_dataset.py` instead.")

import multiprocessing
import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

# from src.dataset.generate_dataset import save
from src.dataset.generate_wave import WaveCollection, WaveGenerator

folder_name = 'wave_dataset'
os.mkdir(f'datasets/{folder_name}')

def worker(wave_generator, num_waves: int | tuple[int, int], num_samples_per_worker, seed, result_queue) -> None:
    gen_seed, count_seed = seed.spawn(2)
    np.random.seed(gen_seed.generate_state(1)[0])
    if isinstance(num_waves, tuple):
        rng = np.random.default_rng(count_seed)
        nw = num_waves
        # allow, but ignore args
        num_waves = lambda *args : int(rng.integers(nw[0], nw[1])) # type: ignore
    wave_collection = WaveCollection(wave_generator, num_waves) # type: ignore
    for _ in range(num_samples_per_worker):
        result_queue.put(wave_collection.create())

@DeprecationWarning
def save_sample(sample, idx, scale, match_range):
        os.mkdir(f'datasets/{folder_name}/{idx}')
        d_params = sample[0]
        data = sample[1]
        with open(f'datasets/{folder_name}/{idx}/params.pkl', 'wb') as f:
            pickle.dump(d_params, f) # save params that generated the wave series

        with open(f'datasets/{folder_name}/{idx}/tensors.pkl', 'wb') as f:
            pickle.dump(data, f)
        raise NotImplementedError('Not implemented for new batch dataset')
        save(wave_series=data, path=f'datasets/{folder_name}/{idx}', scale=scale, match_range=match_range)

ctx = multiprocessing.get_context('fork')
result_queue = ctx.Queue(maxsize=10_000)

num_workers: int = os.cpu_count() # type: ignore
seeds = np.random.SeedSequence(42).spawn(num_workers)
num_samples = 10_000
base, extra = divmod(num_samples, num_workers)
counts = [base + (i < extra) for i in range(num_workers)]


def create_wave_generator():
    return WaveGenerator(
        resolution_px_per_km = 2,
        resolution_seconds_per_time_step = 30,
        angle = lambda *args : np.random.uniform(0, 360), # allow, but ignore args
        wavelength = lambda *args : np.random.uniform(5, 30), # allow, but ignore args
        amplitude = lambda *args : np.random.uniform(2, 10), # allow, but ignore args
        phase = lambda *args : np.random.uniform(0, 2 * np.pi), # allow, but ignore args
        period = lambda *args : np.random.uniform(5, 25), # allow, but ignore args
        alpha = lambda *args : np.random.uniform(0.2, 0.8), # allow, but ignore args
        time_steps = 7,
        img_shape = (256, 256),
        num_waves=None
    )


processes = [ctx.Process(target=worker, args=(create_wave_generator(), (1, 5), counts[i], seeds[i], result_queue)) for i in range(num_workers)]
for p in processes:
    p.start()
'''
sephamore = threading.Semaphore(10_000)

def on_done(future):
    sephamore.release()
    if future.exception() is not None:
        print(f"Error in thread: {future.exception()}")

with ThreadPoolExecutor(max_workers=32) as pool:
    for index in tqdm(range(num_samples)):
        sample = result_queue.get()
        sephamore.acquire()
        pool.submit(save_sample, sample, index, 'normalize', None).add_done_callback(on_done)
        del sample
'''
for p in processes:
    p.join()
