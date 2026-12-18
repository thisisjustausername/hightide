# %% Imports
import os
from collections import defaultdict

import numpy as np
import orjson
import torch
from torch import Tensor
from tqdm import tqdm

import src.parameters as params
from src.phase_predictor.phase_predictor import (
    prediction_from_dataset,
)

################################################################################################
# Hyperparameter tuning
RUN = 3
samples_amount = 100  # test with first 100 samples (first batch)

learning_rate = 0.1
patience = 25
improvement_threshold = 1e-6
loss_stop = 1e-5 # 1e-4
steps = 600

################################################################################################


def mse(pred: Tensor, true: Tensor):
    '''
    ((pred - true) ** 2).mean()
    '''
    return ((pred - true) ** 2).mean()

# Use new batch-based dataset format
BATCH_SIZE = 1000
dataset = 'wave_dataset_2'

def test_hyperparameter_tuning():
    results = []
    for i in tqdm(range(samples_amount), desc='Predicting wave phases'):
        result = prediction_from_dataset(
            item=i,
            # time_steps=7,
            # image_shape=(256, 256),
            loss_func=mse,
            learning_rate=learning_rate,
            patience=patience,
            improvement_threshold=improvement_threshold,
            loss_stop=loss_stop,
            steps=steps,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
            verbose=False,
            dataset_folder=dataset,
            batch_size=BATCH_SIZE
        )
        results.append(result)

    with open(os.path.join(params.dataset_base_path, 'hyperparameter_tuning', dataset, f'{RUN}_raw.json'), 'wb') as f:
        f.write(orjson.dumps(
            [{k: v  if k not in ['diff', 'pred_wave', 'original_wave'] else v.numpy().tolist() for k, v in r.items()} for r in results], option=orjson.OPT_INDENT_2
        ))
    return results

CONFIG_KEYS = ['loss_func_name', 'learning_rate', 'patience', 'improvement_threshold', 'loss_stop', 'factor', 'steps']


def load_results(dataset: str) -> list[dict]:
    with open(os.path.join(params.dataset_base_path, 'hyperparameter_tuning', dataset, f'{RUN}_raw.json'), 'rb') as f:
        return orjson.loads(f.read())

def print_config(data: list[dict]) -> None:
    # keys missing in older result files are skipped
    print('\n'.join(f'{k}: {data[0][k]}' for k in CONFIG_KEYS if k in data[0]))


def group_by_waves(data: list[dict]) -> dict[int, list[dict]]:
    waves = defaultdict(list)
    for r in data:
        waves[r['number_of_waves']].append(r)
    return dict(sorted(waves.items()))


def print_wave_stats(waves: dict[int, list[dict]]) -> None:
    for n, results in waves.items():
        steps = [r['actual_steps'] for r in results]
        losses = [r['loss'] for r in results]
        early = sum(1 for r in results if r['early_stopping'] is not None) / len(results) * 100
        early_patience = sum(1 for r in results if r['early_stopping'] == 'patience') / len(results) * 100
        early_loss_stop = sum(1 for r in results if r['early_stopping'] == 'loss_stop') / len(results) * 100
        phase_diff = np.array([np.array(r['phases']) - np.array(r['original_phases']) for r in results])
        print(
            f'Number of waves:     {n}\n'
            f'Samples:             {len(results)}\n'
            f'Avg Actual Steps:    {np.mean(steps):.5f}\n'
            f'Median Actual Steps: {np.median(steps):.5f}\n'
            f'Avg Loss:            {np.mean(losses):.5f}\n'
            f'Median Loss:         {np.median(losses):.5f}\n'
            f'Early Stopping:      {early:.1f}%\n'
            f'  - Patience:          {early_patience:.1f}%\n'
            f'  - Loss Stop:         {early_loss_stop:.1f}%\n'
            f'Avg phase diff:      {np.array2string(phase_diff.mean(axis=0), precision=2)}\n'
            f'Median phase diff:   {np.array2string(np.median(phase_diff, axis=0), precision=2)}\n'
        )


results = test_hyperparameter_tuning()
# results = load_results(dataset=dataset)
print_config(results)
print()
print_wave_stats(group_by_waves(results))
