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
samples_amount = 10  # test with first 100 samples (first batch)

learning_rate = 0.3
patience = 50
improvement_threshold = 1e-5
loss_stop = 0.0001 # 1e-4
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

def test_hyperparameter_tuning(
    learning_rate: float = learning_rate,
    patience: int = patience,
    improvement_threshold: float = improvement_threshold,
    loss_stop: float = loss_stop,
    steps: int = steps,
    save_raw: bool = True,
    show_progress: bool = True
) -> list[dict]:
    """
    Test hyperparameters on the first `samples_amount` samples of the dataset and save results to a JSON file.

    Args:
        learning_rate (float): Learning rate for the optimizer.
        patience (int): Number of epochs with no improvement after which training will be stopped.
        improvement_threshold (float): Minimum change in the monitored quantity to qualify as an improvement.
        loss_stop (float): Loss value at which training will be stopped.
        steps (int): Maximum number of training steps.
        save_raw (bool): Whether to save the raw results (including the images, about 4 GB per run) to `<RUN>_raw.json`.
        show_progress (bool): Whether to show a progress bar over the samples.
    Returns:
        list[dict]: List of dictionaries containing the results for each sample.
    """
    results = []
    for i in tqdm(range(samples_amount), desc='Predicting wave phases', disable=not show_progress):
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

    if not save_raw:
        return results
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

def plot_wave_stats(waves: dict[int, list[dict]], save_dir: str, title: tuple[str, str] | None = None) -> None:
    """
    Plot the results of one hyperparameter run, coloured by number of waves.

    Saves PNGs to save_dir:
        loss_curves.png         all loss curves with early stopping point (dot) and picked best step (cross),
                                based on the single loss plot of visualize_prediction_results in phase_predictor.py
        loss_distribution.png   distribution of the final loss of all samples

    Args:
        waves (dict[int, list[dict]]): Results grouped by number of waves (output of group_by_waves).
        save_dir (str): Directory to save the plots to.
        title (tuple[str, str] | None): Optional title to add to the plots. If None, the hyperparameter configuration is used.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from matplotlib.lines import Line2D

    os.makedirs(save_dir, exist_ok=True)
    wave_numbers = sorted(waves.keys())
    # turbo without its darkest ends, so neighbouring wave numbers are distinct but the colours stay calm
    colors = dict(zip(wave_numbers, [tuple(c[:3]) for c in matplotlib.colormaps['turbo'](np.linspace(0.1, 0.9, len(wave_numbers)))]))
    config = next(iter(waves.values()))[0]
    title_config = f"lr={config['learning_rate']:g}, patience={config['patience']}, improvement threshold={config['improvement_threshold']:g}, loss stop={config['loss_stop']:g}"

    # 1. all loss curves with early stopping point and picked best step
    fig, ax = plt.subplots(figsize=(10, 6))
    for n in wave_numbers:
        for r in waves[n]:
            losses = r['losses']
            ax.plot(losses, color=colors[n], alpha=0.35, linewidth=0.8)
            if r.get('early_stopping'):
                ax.scatter(len(losses) - 1, losses[-1], color=colors[n], alpha=0.6, s=12, linewidths=0, zorder=3)
            if r.get('best_step') is not None and 0 <= r['best_step'] < len(losses):
                ax.scatter(r['best_step'], losses[r['best_step']], color=colors[n], marker='x', s=24, linewidths=1.2, zorder=4)
    ax.set_yscale('log')
    ax.set_title(f'Loss over iterations\n{title_config}' if title is None else title[0], fontsize=10)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.legend(handles=[
        *[Line2D([], [], color=colors[n], label=f'{n} wave{"s" if n > 1 else ""}') for n in wave_numbers],
        # marker colours depend on the number of waves, so the legend shows them in grey
        Line2D([], [], color='0.3', alpha=0.6, marker='o', linestyle='', markersize=4, label='Early stop'),
        Line2D([], [], color='0.3', marker='x', linestyle='', markersize=5, label='Best step'),
    ], fontsize=8)
    fig.savefig(os.path.join(save_dir, 'loss_curves.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)

    # 2. distribution of the final loss of each sample
    df = pd.DataFrame([{'loss': r['loss'], 'waves': n} for n in wave_numbers for r in waves[n]])
    fig, ax = plt.subplots(figsize=(10, 5))
    # log scale needs positive values
    sns.histplot(data=df[df['loss'] > 0], x='loss', hue='waves', palette=colors, multiple='stack', log_scale=True, bins=40, ax=ax)
    ax.set_title(f'Distribution of the final loss per sample\n{title_config}' if title is None else title[1], fontsize=10)
    ax.set_xlabel('Final loss')
    ax.set_ylabel('Samples')
    fig.savefig(os.path.join(save_dir, 'loss_distribution.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    results = test_hyperparameter_tuning()
    # results = load_results(dataset=dataset)
    print_config(results)
    print()
    print_wave_stats(group_by_waves(results))
    plot_wave_stats(group_by_waves(results), os.path.join(params.dataset_base_path, 'hyperparameter_tuning', dataset, 'plots', str(RUN)))
