
import os
from collections.abc import Mapping
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import src.robustness_test.monte_carlo.parameters as params

# ── Statistics ────────────────────────────────────────────────────────────────

matplotlib.use('Agg')  # headless plotting


def _distribution(values: list[float] | np.ndarray) -> dict[str, list] | None:
    """
    Compute a histogram of the given values.

    Args:
        values (list[float] | np.ndarray): Values to compute the distribution of

    Returns:
        dict[str, list] | None: {'counts', 'bin_edges'} with NUM_HIST_BINS bins, None if values is empty
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    counts, bin_edges = np.histogram(values, bins=params.NUM_HIST_BINS)
    return {'counts': counts.tolist(), 'bin_edges': bin_edges.tolist()}


def _mean(x: np.ndarray) -> float | None:
    return float(np.mean(x)) if x.size else None


def _median(x: np.ndarray) -> float | None:
    return float(np.median(x)) if x.size else None


def _loss_statistics(loss: np.ndarray) -> dict[str, Any]:
    """
    Summarize the final losses of a set of runs.

    Args:
        loss (np.ndarray): Final loss per run

    Returns:
        dict[str, Any]: Number of runs, fraction below each LOSS_THRESHOLD, mean, median and distribution of the loss
    """
    return {
        'num_runs': int(loss.size),
        'fraction_below_loss': {str(L): _mean(loss < L) for L in params.LOSS_THRESHOLDS},
        'loss_mean': _mean(loss),
        'loss_median': _median(loss),
        'loss_distribution': _distribution(loss),
    }


def _offset_statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Summarize single start records of one offset bucket (or all buckets pooled).

    Args:
        records (list[dict[str, Any]]): Records with loss, phase_errors, subwave_index (output of organize_results)

    Returns:
        dict[str, Any]: Loss statistics plus statistics of the mean phase error and the phase error of the perturbed subwave
    """
    loss = np.array([r['loss'] for r in records], dtype=float)
    phase_error = np.array([np.mean(r['phase_errors']) for r in records], dtype=float)
    perturbed_phase_error = np.array([r['phase_errors'][r['subwave_index']] for r in records], dtype=float)

    return _loss_statistics(loss) | {
        # mean phase error over all subwaves
        'phase_error_mean': _mean(phase_error),
        'phase_error_median': _median(phase_error),
        'phase_error_distribution': _distribution(phase_error),

        # phase error of the perturbed subwave
        'perturbed_phase_error_mean': _mean(perturbed_phase_error),
        'perturbed_phase_error_median': _median(perturbed_phase_error),
        'perturbed_phase_error_distribution': _distribution(perturbed_phase_error),
    }


def _i_step_statistics(records: list[dict[str, Any]], is_last: bool) -> dict[str, Any]:
    """
    Summarize the i-step improvement records of one bucket (or all buckets pooled).

    Args:
        records (list[dict[str, Any]]): Records with loss, single_init_loss, loss_gain, relative_gain, best_run_idx
        is_last (bool): True for i == NUM_STARTS, additionally saves the raw loss gains and best run indices

    Returns:
        dict[str, Any]: Statistics (fractions, means, medians, distributions) of the records
    """
    loss = np.array([r['loss'] for r in records], dtype=float)
    single = np.array([r['single_init_loss'] for r in records], dtype=float)
    gain = np.array([r['loss_gain'] for r in records], dtype=float)
    rel = np.array([r['relative_gain'] for r in records], dtype=float)

    stats: dict[str, Any] = _loss_statistics(loss) | {
        'fraction_improved': _mean(gain > 0),
        'fraction_worse': _mean(gain < 0),

        # loss gain (including runs without improvement)
        'loss_gain_mean': _mean(gain),
        'loss_gain_median': _median(gain),
        'loss_gain_distribution': _distribution(gain),

        # relative gain
        'relative_gain_mean': _mean(rel),
        'relative_gain_median': _median(rel),
        'relative_gain_distribution': _distribution(rel),

        # (single init loss, i-start loss) pairs
        'single_vs_multi_losses': [[float(s), float(m)] for s, m in zip(single, loss)],
    }

    if is_last:
        stats['loss_gains'] = gain.tolist()
        stats['best_run_indices'] = [int(r['best_run_idx']) for r in records]

    return stats


def _plot_band(ax: Axes, data: pd.DataFrame, column: str, label: str, color: Any) -> None:
    """
    Plot the median of `column` per offset with a 25-75 % band and a min-max band.

    Args:
        ax (Axes): Axes to plot on
        data (pd.DataFrame): Table with an offset column and `column`
        column (str): Column to aggregate per offset
        label (str): Legend label of the median line
        color (Any): Matplotlib color of line and bands
    """
    per_offset = (
        data
        .groupby('offset')[column]
        .agg(
            median='median',
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
            min='min',
            max='max',
        )
        .sort_index()
    )
    offsets = per_offset.index.to_numpy(dtype=float)
    median = per_offset['median'].to_numpy(dtype=float)
    q25 = per_offset['q25'].to_numpy(dtype=float)
    q75 = per_offset['q75'].to_numpy(dtype=float)
    low = per_offset['min'].to_numpy(dtype=float)
    high = per_offset['max'].to_numpy(dtype=float)

    ax.fill_between(offsets, low, high, color=color, alpha=0.12, linewidth=0)
    ax.fill_between(offsets, q25, q75, color=color, alpha=0.28, linewidth=0)
    ax.plot(offsets, median, color=color, linewidth=2, marker='o', markersize=5, label=f'{label}: median')
    ax.plot(offsets, low, color=color, linewidth=0.8, linestyle=':')
    ax.plot(offsets, high, color=color, linewidth=0.8, linestyle=':')


def _band_legend(ax: Axes, color: Any) -> None:
    """
    Add a lower right legend with the median lines plus entries explaining the bands drawn by _plot_band.

    Args:
        ax (Axes): Axes with one or more _plot_band series
        color (Any): Color of the band legend entries (neutral grey if several series share the legend)
    """
    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Patch(facecolor=color, alpha=0.28, linewidth=0),
        (Patch(facecolor=color, alpha=0.12, linewidth=0), Line2D([], [], color=color, linewidth=0.8, linestyle=':')),
    ]
    labels += ['25–75 % of runs', 'min–max']
    ax.legend(handles, labels, loc='lower right')


def _set_offset_ticks(ax: Axes, offsets: list[float], positions: list[float] | None = None, max_labels: int = 21) -> None:
    """
    Put a tick at every offset but only label every k-th one so the labels do not overlap.

    Labels are chosen symmetrically around offset 0 if it is present.

    Args:
        ax (Axes): Axes to set the x ticks on
        offsets (list[float]): Sorted offset values
        positions (list[float] | None): Tick positions (e.g. 0..n-1 for categorical seaborn plots); defaults to offsets
        max_labels (int): Maximum number of labeled ticks
    """
    positions = list(offsets) if positions is None else list(positions)
    step = max(1, int(np.ceil(len(offsets) / max_labels)))
    anchor = offsets.index(0.0) if 0.0 in offsets else 0
    labels = [f'{o:g}' if (idx - anchor) % step == 0 else '' for idx, o in enumerate(offsets)]
    ax.set_xticks(positions, labels)


def plot_offset_distributions(
    offset_results: Mapping[str, list[dict[str, Any]]],
    output_dir: str,
    perturbed_param: str = params.PERTURBED_PARAM
) -> None:
    """
    Plot the distributions of the raw single start results per perturbation offset with seaborn.

    Saves PNGs to <output_dir>/plots/:
        loss_by_offset.png            median loss per offset with 25-75 % and min-max band
        loss_ecdf.png                 ECDF of the loss (fraction of runs below loss L)
        phase_error_by_offset.png     phase error of the perturbed subwave per offset

    Args:
        offset_results (Mapping[str, list[dict[str, Any]]]): offset -> list of run records with loss, phase_errors,
            subwave_index (output of organize_results)
        output_dir (str): Directory in which the plots folder is created
        perturbed_param (str): The parameter of the subwave to perturb
    """
    plot_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = pd.DataFrame([{
        'offset': float(offset),
        'loss': r['loss'],
        'phase_error': float(np.mean(r['phase_errors'])),
        'perturbed_phase_error': r['phase_errors'][r['subwave_index']],
    } for offset, records in offset_results.items() for r in records])
    if df.empty:
        return

    color = sns.color_palette('Blues', 4)[-1]
    offset_label = f'Perturbation offset of {perturbed_param}'

    def save(fig: Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, name), dpi=150)
        plt.close(fig)

    # 1. Median loss per offset with 25-75 % band and min-max band
    fig, ax = plt.subplots(figsize=(9, 5))
    _plot_band(ax, df, 'loss', 'Single start', color)
    ax.set_yscale('log')
    _set_offset_ticks(ax, sorted(df['offset'].unique()))
    ax.set(xlabel=offset_label, ylabel='Loss', title='Median loss per offset')
    _band_legend(ax, color)
    save(fig, 'loss_by_offset.png')

    # 2. ECDF of loss: y at L = fraction of runs with loss < L
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.ecdfplot(data=df, x='loss', color=color, log_scale=True, ax=ax)
    for threshold in params.LOSS_THRESHOLDS:
        ax.axvline(threshold, color='0.5', linestyle=':', linewidth=0.8)
    ax.set(xlabel='Loss', ylabel='Fraction of runs with loss ≤ L', title='Loss ECDF (single start)')
    save(fig, 'loss_ecdf.png')

    # 3. Phase error of the perturbed subwave per offset
    fig, ax = plt.subplots(figsize=(9, 5))
    offset_order = sorted(df['offset'].unique())
    sns.boxplot(data=df, x='offset', y='perturbed_phase_error', order=offset_order, ax=ax, showfliers=False, linewidth=1, color=color)
    sns.stripplot(data=df, x='offset', y='perturbed_phase_error', order=offset_order, ax=ax, color='0.25', size=2.5, alpha=0.5, jitter=0.25)
    _set_offset_ticks(ax, offset_order, positions=list(range(len(offset_order))))
    ax.set(xlabel=offset_label, ylabel='Phase error of perturbed subwave', title='Phase error of the perturbed subwave per offset')
    save(fig, 'phase_error_by_offset.png')


def plot_i_step_distributions(
    i_step_improvements: Mapping[int, Mapping[str, list[dict[str, Any]]]],
    output_dir: str,
    perturbed_param: str = params.PERTURBED_PARAM
) -> None:
    """
    Plot the distributions of the raw (unbinned) i-step results with seaborn.

    The single start for i starts is the zero init run for i * OPT_STEPS steps (same total amount of steps).

    Saves PNGs to <output_dir>/plots/:
        loss_vs_starts.png            loss per number of starts, single vs multi start, log scale
        loss_ecdf.png                 ECDF of the loss per number of starts (fraction below loss L), single vs multi start
        loss_gain_vs_starts.png       absolute loss gain over single start per number of starts
        relative_gain_vs_starts.png   relative loss gain over single start per number of starts
        single_vs_multi_scatter.png   single start loss vs NUM_STARTS loss per run
        relative_gain_by_offset.png   relative gain for NUM_STARTS per perturbation offset
        loss_by_offset.png            median loss per offset with 25-75 % and min-max band, single start vs NUM_STARTS

    Args:
        i_step_improvements (Mapping[int, Mapping[str, list[dict[str, Any]]]]): i -> offset -> list of run records
            with loss, single_init_loss, loss_gain, relative_gain
        output_dir (str): Directory in which the plots folder is created
        perturbed_param (str): The parameter of the subwave to perturb
    """
    plot_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    sns.set_theme(style='whitegrid')

    # Per-run table: one row per (num_starts, run); single_init_loss is the single start with num_starts * OPT_STEPS steps
    rows = []
    for i, buckets in i_step_improvements.items():
        for offset, records in buckets.items():
            for r in records:
                rows.append({
                    'num_starts': int(i),
                    'offset': float(offset),
                    'loss': r['loss'],
                    'single_init_loss': r['single_init_loss'],
                    'loss_gain': r['loss_gain'],
                    'relative_gain': r['relative_gain'],
                })
    df = pd.DataFrame(rows)
    if df.empty:
        return

    # Long-form table: one row per (num_starts, method, run) with method in {multi-start, single-start}
    multi_label, single_label = 'Multi-start', 'Single start (same steps)'
    long = pd.concat([
        df[['num_starts', 'offset', 'loss']].assign(method=multi_label),
        df[['num_starts', 'offset', 'single_init_loss']].rename(columns={'single_init_loss': 'loss'}).assign(method=single_label),
    ], ignore_index=True)
    method_order = [single_label, multi_label]
    method_palette = {single_label: '0.55', multi_label: sns.color_palette('Blues', 4)[-1]}

    max_starts = max(int(i) for i in i_step_improvements)
    max_steps = max_starts * params.OPT_STEPS
    gains: pd.DataFrame = df.loc[df['num_starts'] > 1]
    last: pd.DataFrame = df.loc[df['num_starts'] == max_starts]
    order = sorted(df['num_starts'].unique())
    palette = sns.color_palette('Blues', n_colors=len(order) + 2)[2:]  # skip the palest steps
    budget_label = f'Number of starts (single start: starts × {params.OPT_STEPS} steps)'

    def save(fig: Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, name), dpi=150)
        plt.close(fig)

    def box_with_points(data: pd.DataFrame, x: str, y: str, ax: Axes, colored: bool = True) -> None:
        x_order = sorted(data[x].unique())
        box_kwargs: dict[str, Any] = {'hue': x, 'palette': palette[-len(x_order):], 'legend': False} if colored else {'color': palette[-1]}
        sns.boxplot(data=data, x=x, y=y, order=x_order, ax=ax, showfliers=False, linewidth=1, **box_kwargs)
        sns.stripplot(data=data, x=x, y=y, order=x_order, ax=ax, color='0.25', size=2.5, alpha=0.5, jitter=0.25)

    def zero_line(ax: Axes) -> None:
        ax.axhline(0.0, color='0.3', linestyle='--', linewidth=0.8)

    # 1. Loss per number of starts, single vs multi start with the same total amount of steps
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=long, x='num_starts', y='loss', hue='method', hue_order=method_order, palette=method_palette,
                order=order, ax=ax, showfliers=False, linewidth=1)
    sns.stripplot(data=long, x='num_starts', y='loss', hue='method', hue_order=method_order, order=order, ax=ax,
                  palette={k: '0.25' for k in method_order}, dodge=True, size=2.5, alpha=0.5, jitter=0.15, legend=False)
    ax.set_yscale('log')
    ax.set(xlabel=budget_label, ylabel='Loss', title='Loss per number of starts (same total steps)')
    ax.legend(title=None, loc='upper right')
    save(fig, 'loss_vs_starts.png')

    # 2. ECDF of loss: y at L = fraction of runs with loss < L, multi start (colored) and single start (grey) per budget
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.ecdfplot(data=df, x='loss', hue='num_starts', hue_order=order, palette=palette, log_scale=True, ax=ax)
    sns.ecdfplot(data=df, x='single_init_loss', hue='num_starts', hue_order=order, palette=sns.color_palette('Greys', n_colors=len(order) + 2)[2:],
                 log_scale=True, ax=ax, linestyle='--', legend=False)
    for threshold in params.LOSS_THRESHOLDS:
        ax.axvline(threshold, color='0.5', linestyle=':', linewidth=0.8)
    ax.set(xlabel='Loss', ylabel='Fraction of runs with loss ≤ L',
           title='Loss ECDF per number of starts (solid: multi start, dashed grey: single start, same steps)')
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title('Starts')
    save(fig, 'loss_ecdf.png')

    # 3. Absolute loss gain (including runs without improvement); can be negative, as the single start runs equally many steps
    fig, ax = plt.subplots(figsize=(9, 5))
    box_with_points(gains, 'num_starts', 'loss_gain', ax)
    gain_values = np.abs(gains['loss_gain'].to_numpy(dtype=float))
    nonzero = gain_values[gain_values > 0]
    if nonzero.size:
        lin_threshold = 10.0 ** np.floor(np.log10(float(nonzero.min())))
        ax.set_yscale('symlog', linthresh=lin_threshold, linscale=0.5)
    zero_line(ax)
    ax.set(xlabel=budget_label, ylabel='Loss gain vs. single start (symlog)', title='Absolute loss gain per number of starts (same total steps)')
    save(fig, 'loss_gain_vs_starts.png')

    # 4. Relative loss gain
    fig, ax = plt.subplots(figsize=(9, 5))
    box_with_points(gains, 'num_starts', 'relative_gain', ax)
    zero_line(ax)
    ax.set(xlabel=budget_label, ylabel='Relative loss gain vs. single start', title='Relative loss gain per number of starts (same total steps)')
    save(fig, 'relative_gain_vs_starts.png')

    # 5. Single start loss (max_steps) vs NUM_STARTS loss
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.scatterplot(data=last, x='single_init_loss', y='loss', ax=ax, color=palette[-1], s=20, alpha=0.7, edgecolor='white', linewidth=0.5)
    scatter_values = last[['single_init_loss', 'loss']].to_numpy(dtype=float)
    lo, hi = float(scatter_values.min()), float(scatter_values.max())
    ax.plot([lo, hi], [lo, hi], color='0.5', linestyle='--', linewidth=1, label='y = x (no gain)')
    ax.set(xscale='log', yscale='log', xlabel=f'Single start loss, {max_steps} steps', ylabel=f'Loss with {max_starts} starts',
           title=f'Single start vs. {max_starts} starts ({max_steps} steps each)')
    ax.legend(loc='upper left')
    save(fig, 'single_vs_multi_scatter.png')

    # 6. Relative gain per perturbation offset for NUM_STARTS
    fig, ax = plt.subplots(figsize=(9, 5))
    box_with_points(last, 'offset', 'relative_gain', ax, colored=False)
    last_offsets = sorted(last['offset'].unique())
    _set_offset_ticks(ax, last_offsets, positions=list(range(len(last_offsets))))
    zero_line(ax)
    ax.set(xlabel=f'Perturbation offset of {perturbed_param}', ylabel='Relative loss gain vs. single start',
           title=f'Relative loss gain per offset ({max_starts} starts vs. single start, {max_steps} steps each)')
    save(fig, 'relative_gain_by_offset.png')

    # 7. Median loss per offset with 25-75 % band and min-max band, single start vs NUM_STARTS (same total steps)
    fig, ax = plt.subplots(figsize=(9, 5))
    series = [('single_init_loss', f'Single start ({max_steps} steps)', '0.45'), ('loss', f'{max_starts} starts', palette[-1])]
    for column, label, color in series:
        _plot_band(ax, last, column, label, color)

    ax.set_yscale('log')
    _set_offset_ticks(ax, sorted(last['offset'].unique()))
    ax.set(xlabel=f'Perturbation offset of {perturbed_param}', ylabel='Loss',
           title=f'Median loss per offset ({max_starts} starts vs. single start, {max_steps} steps each)')
    _band_legend(ax, '0.5')
    save(fig, 'loss_by_offset.png')
