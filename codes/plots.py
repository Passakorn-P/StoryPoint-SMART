# ==================================================================
# plots.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Publication figure generation and visualization of evaluation metrics.
# ==================================================================

from __future__ import annotations

import colorsys
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

if __package__:
    from . import configs, stats
else:
    import configs
    import stats


def load_required_stats(force_recompute_stats: bool = False):
    rq1_summary_path = configs.stats_dir / configs.rq1_summary_name
    rq2_rankings_path = configs.stats_dir / configs.rq2_rankings_name
    rq2_selection_path = configs.stats_dir / configs.rq2_selection_name
    required_paths = [rq1_summary_path, rq2_rankings_path, rq2_selection_path]
    if force_recompute_stats or any(not path.exists() for path in required_paths):
        stats.run()
    return (
        pd.read_parquet(rq1_summary_path),
        pd.read_parquet(rq2_rankings_path),
        json.loads(rq2_selection_path.read_text(encoding=configs.default_encoding)),
    )


def save_figure(figure, filename: str) -> str:
    configs.figures_dir.mkdir(parents=True, exist_ok=True)
    path = configs.figures_dir / filename
    figure.savefig(path, format='eps', dpi=300, bbox_inches='tight')
    plt.close(figure)
    return str(path)


def flip_legend_items(items, n_columns: int):
    """Make a multi-row Matplotlib legend read left-to-right by row."""
    return list(itertools.chain.from_iterable(items[index::n_columns] for index in range(n_columns)))


def baseline_label(pipeline_name: str) -> str:
    return configs.baseline_tex_labels.get(pipeline_name, pipeline_name)


def smart_code_label(pipeline_name: str) -> str:
    return pipeline_name.split('_', 1)[0].replace('X', 'L')


def expanded_smart_label(pipeline_name: str) -> str:
    code, family = pipeline_name.rsplit('_', 1)
    code = code.replace('X', 'L')
    components = [configs.smart_axis_maps[axis][value] for axis, value in zip(('x', 'y', 'z'), code)]
    return f"({', '.join(components)})$\\times${family}"


def load_full_calibration_results(results_dir: Path | None = None) -> pd.DataFrame:
    """Load complete predictions without the stats-stage testing row limit."""
    results_dir = Path(results_dir or configs.estimation_dir)
    columns = ['actual', 'predicted', 'pipeline']
    summary_path = results_dir / '__summary_all.parquet'
    if summary_path.exists():
        df = pd.read_parquet(summary_path)
        return df
    frames = []
    for path in sorted(results_dir.glob('**/*.parquet')):
        if path.name.startswith('__'):
            continue
        frame = pd.read_parquet(path)
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ValueError(f'{path} is missing calibration columns: {", ".join(missing)}')
        frames.append(frame[columns])
    if not frames:
        raise FileNotFoundError(f'No experiment parquet files found under {results_dir}')
    return pd.concat(frames, ignore_index=True)


def plot_accuracy_spread(rq1_summary: pd.DataFrame) -> str:
    conventional = rq1_summary[rq1_summary['family'].isin(configs.conventional_family_order)].copy()
    baselines = rq1_summary[rq1_summary['pipeline'].isin(configs.deep_baseline_order)].copy()
    panels = [('mdae_wl', 'MdAE Net Wins'), ('smape_wl', 'sMAPE Net Wins'), ('lsd_wl', 'LSD Net Wins')]
    global_positive = max(float(rq1_summary[column].max()) for column, _ in panels)
    global_negative = max(float(-rq1_summary[column].min()) for column, _ in panels)
    y_limits = (-global_negative * 1.06, global_positive * 1.06)

    figure, axes = plt.subplots(1, 3, figsize=(9, 3.5), sharex=True, layout='constrained')
    layout_engine = figure.get_layout_engine()
    if layout_engine is not None:
        getattr(layout_engine, 'set')(**{'w_pad': 0.08, 'wspace': 0.06})

    legend_handles = []
    legend_labels = []
    for family in configs.legend_order:
        if family not in configs.family_colours:
            continue
        legend_handles.append(
            plt.Line2D(
                [0], [0], marker=configs.family_markers[family], color='w',
                markerfacecolor=configs.family_colours[family],
                markeredgecolor=configs.family_colours[family], markeredgewidth=0.8,
                markersize=9,
            )
        )
        legend_labels.append(baseline_label(family))

    for axis, (y_column, y_label) in zip(axes, panels):
        for family in configs.conventional_family_order:
            family_rows = conventional[conventional['family'] == family]
            axis.scatter(
                family_rows['mae_wl'], family_rows[y_column],
                color=configs.family_colours[family], edgecolor=configs.family_colours[family],
                linewidth=0.8, s=configs.family_sizes[family], marker=configs.family_markers[family],
                alpha=0.9, zorder=configs.family_zorder.get(family, 3),
            )
        for family in configs.deep_baseline_order:
            row = baselines[baselines['pipeline'] == family]
            if row.empty:
                continue
            axis.scatter(
                row['mae_wl'], row[y_column],
                color=configs.family_colours[family], edgecolor=configs.family_colours[family],
                linewidth=0.8, s=configs.family_sizes[family], marker=configs.family_markers[family],
                alpha=0.9, zorder=configs.family_zorder.get(family, 3),
            )
        axis.axhline(0, color='black', linestyle='--', linewidth=0.7, alpha=0.5)
        axis.axvline(0, color='black', linestyle='--', linewidth=0.7, alpha=0.5)
        axis.set_xlabel('MAE Net Wins', fontsize=9, fontweight='bold')
        axis.set_ylabel(y_label, fontsize=10, fontweight='bold')
        axis.set_ylim(y_limits)
        axis.tick_params(labelsize=9)
        axis.grid(linestyle=':', alpha=0.35)

    for axis in axes[1:]:
        axis.tick_params(axis='y', labelleft=False)

    n_columns = min(len(legend_handles), 5)
    figure.legend(
        flip_legend_items(legend_handles, n_columns),
        flip_legend_items(legend_labels, n_columns),
        loc='outside lower center', ncol=n_columns, fontsize=8, framealpha=0.9,
    )
    figure.suptitle('Accuracy / spread trade-off', fontsize=14, fontweight='bold')
    return save_figure(figure, configs.accuracy_spread_name)


def shade_colour(colour: str, factor: float):
    red, green, blue = matplotlib.colors.to_rgb(colour)
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    lightness = max(0.0, min(1.0, lightness * factor))
    return colorsys.hls_to_rgb(hue, lightness, saturation)


def plot_rank_boxplot(rankings: pd.DataFrame, selection: dict) -> str:
    top_gbm = selection['top_gbm']
    top_svr = selection['top_svr']
    datasets = sorted(rankings['dataset'].unique())
    order = top_gbm + top_svr + configs.deep_baseline_order
    colours = [shade_colour(configs.family_colours['GBM'], factor) for factor in np.linspace(1.5, 0.75, len(top_gbm))]
    colours.extend(shade_colour(configs.family_colours['SVR'], factor) for factor in np.linspace(1.5, 0.75, len(top_svr)))
    colours.extend(configs.family_colours[pipeline_name] for pipeline_name in configs.deep_baseline_order)
    hatches = ['' for _ in range(len(top_gbm) + len(top_svr))]
    hatches.extend('' if 'BiLSTM' in pipeline_name else '///' for pipeline_name in configs.deep_baseline_order)
    labels = [f'{smart_code_label(pipeline_name)}$\\times${pipeline_name.rsplit("_", 1)[-1]}' for pipeline_name in top_gbm + top_svr]
    labels.extend(baseline_label(pipeline_name) for pipeline_name in configs.deep_baseline_order)

    figure, axes = plt.subplots(4, 4, figsize=(12, 12), sharey=True)
    axes = axes.flatten()
    rank_columns = [f'rank_{metric_name}' for metric_name in configs.metric_names]
    x_positions = np.arange(1, len(order) + 1)

    for axis_index, dataset_name in enumerate(datasets):
        axis = axes[axis_index]
        subset = rankings[rankings['dataset'] == dataset_name].set_index('pipeline')
        data = [
            subset.loc[pipeline_name, rank_columns].to_numpy(dtype=float)
            if pipeline_name in subset.index else np.array([np.nan])
            for pipeline_name in order
        ]
        valid_indices = []
        valid_positions = []
        valid_data = []
        for index, (position, values) in enumerate(zip(x_positions, data)):
            clean_values = values[~np.isnan(values)]
            if len(clean_values) >= 2 and float(np.ptp(clean_values)) > 0:
                valid_indices.append(index)
                valid_positions.append(position)
                valid_data.append(clean_values)
        if valid_data:
            violins = axis.violinplot(
                valid_data, positions=valid_positions, widths=0.7,
                showmeans=False, showmedians=False, showextrema=False,
            )
            for body, index in zip(violins['bodies'], valid_indices):
                body.set_facecolor(colours[index])
                body.set_edgecolor('black')
                body.set_linewidth(0.6)
                body.set_alpha(1.0)
                if hatches[index]:
                    body.set_hatch(hatches[index])
        for position, values, colour in zip(x_positions, data, colours):
            clean_values = values[~np.isnan(values)]
            axis.scatter(
                np.full(len(clean_values), position), clean_values,
                s=10, color=colour, edgecolor='black', linewidth=0.4, zorder=4,
            )
        means = [np.nanmean(values) for values in data]
        axis.scatter(x_positions, means, s=26, color='black', edgecolor='white', linewidth=0.6, zorder=6)
        axis.set_title(configs.dataset_abbrev.get(dataset_name, dataset_name), fontsize=12, fontweight='bold')
        axis.set_xticks([])
        axis.tick_params(axis='y', labelsize=12)
        axis.grid(axis='y', linestyle=':', alpha=0.3)
        axis.set_xlim(0.3, len(order) + 0.7)
        for divider in [len(top_gbm), len(top_gbm) + len(top_svr), len(top_gbm) + len(top_svr) + 2]:
            axis.axvline(divider + 0.5, color='gray', linestyle='--', linewidth=0.6, alpha=0.5)

    for axis in axes[len(datasets):]:
        axis.axis('off')

    figure.text(
        0.008, 0.5, 'Per-metric rank (1 = best of 484 pipelines)',
        rotation=90, va='center', ha='center', fontsize=13, fontweight='bold',
    )
    handles = [
        Patch(facecolor=colour, edgecolor='black', hatch=hatch, label=label)
        for colour, hatch, label in zip(colours, hatches, labels)
    ]
    conventional_count = len(top_gbm) + len(top_svr)
    conventional_legend = figure.legend(
        handles=handles[:conventional_count], loc='lower center', bbox_to_anchor=(0.5, 0.065),
        ncol=conventional_count, fontsize=13, frameon=False,
    )
    figure.add_artist(conventional_legend)
    figure.legend(
        handles=handles[conventional_count:], loc='lower center', bbox_to_anchor=(0.5, 0.04),
        ncol=len(configs.deep_baseline_order), fontsize=13, frameon=False,
    )
    figure.suptitle(
        'Per-dataset rank distribution across four metrics among 484 pipelines\n'
        'Top-3 GBM vs top-3 SVR vs SEQ-DL baselines',
        fontsize=16, fontweight='bold', y=0.985,
    )
    figure.subplots_adjust(top=0.91, bottom=0.115, hspace=0.20, left=0.06, right=0.995, wspace=0.08)
    return save_figure(figure, configs.rank_boxplot_name)


def plot_calibration(selection: dict) -> str:
    results = load_full_calibration_results(configs.estimation_dir)
    top_two_svr = configs.calibration_svr_pipelines
    display_order = top_two_svr + configs.deep_baseline_order
    labels = [expanded_smart_label(pipeline_name) for pipeline_name in top_two_svr]
    labels.extend(baseline_label(pipeline_name) for pipeline_name in configs.deep_baseline_order)
    colours = [configs.family_colours['SVR'] for _ in top_two_svr]
    colours.extend(configs.family_colours[pipeline_name] for pipeline_name in configs.deep_baseline_order)

    raw_storypoints = []
    for dataset_name in configs.datasets:
        raw_storypoints.extend(pd.read_csv(configs.datasets_dir / f'{dataset_name}.csv')['storypoint'].dropna().tolist())
    actual_bins = pd.cut(
        np.asarray(raw_storypoints, dtype=float), bins=configs.calibration_bin_edges,
        labels=configs.calibration_bin_labels, right=True, include_lowest=True,
    )
    pooled_counts = np.asarray([(actual_bins == label).sum() for label in configs.calibration_bin_labels])

    figure = plt.figure(figsize=(8, 7))
    top, bottom = 0.905, 0.10
    strip_fraction = 0.075
    gap_strip_to_panels = 0.035
    strip_bottom = top - strip_fraction * (top - bottom)
    panels_top = strip_bottom - gap_strip_to_panels
    strip_grid = figure.add_gridspec(1, 2, wspace=0.12, top=top, bottom=strip_bottom, left=0.09, right=0.98)
    panel_grid = figure.add_gridspec(3, 2, hspace=0.3, wspace=0.12, top=panels_top, bottom=bottom, left=0.09, right=0.98)
    count_axes = [figure.add_subplot(strip_grid[0, 0]), figure.add_subplot(strip_grid[0, 1])]
    panel_axes = [figure.add_subplot(panel_grid[row, col]) for row in range(3) for col in range(2)]
    x_positions = np.arange(len(configs.calibration_bin_labels))

    for axis, pipeline_name, label, colour in zip(panel_axes, display_order, labels, colours):
        subset = results[results['pipeline'] == pipeline_name]
        actual = subset['actual'].to_numpy(dtype=float)
        predicted = subset['predicted'].to_numpy(dtype=float)
        bins = pd.cut(
            actual, bins=configs.calibration_bin_edges, labels=configs.calibration_bin_labels,
            right=True, include_lowest=True,
        )
        for index, (lower, upper) in enumerate(zip(configs.calibration_band_lower, configs.calibration_band_upper)):
            axis.fill_between(
                [index - 0.5, index + 0.5], [lower, lower], [upper, upper],
                color='#4caf50', alpha=0.15, zorder=0,
            )
        bxp_stats = []
        positions = []
        for index, label_value in enumerate(configs.calibration_bin_labels):
            values = predicted[bins == label_value]
            values = values[values > 0]
            if len(values) < 2:
                continue
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            whisker_low, whisker_high = np.percentile(values, [5, 95])
            bxp_stats.append(
                {
                    'med': median, 'q1': q1, 'q3': q3,
                    'whislo': max(whisker_low, 0.8), 'whishi': whisker_high,
                    'fliers': [], 'label': label_value,
                }
            )
            positions.append(index)
        if bxp_stats:
            axis.bxp(
                bxp_stats, positions=positions, widths=0.52,
                showfliers=False, showmeans=False, manage_ticks=False, patch_artist=True,
                medianprops={'color': 'black', 'linewidth': 1.6},
                boxprops={
                    'facecolor': (*matplotlib.colors.to_rgb(colour), 0.30),
                    'edgecolor': colour, 'linewidth': 0.9,
                },
                whiskerprops={'color': colour, 'linewidth': 0.85},
                capprops={'color': colour, 'linewidth': 0.85},
            )
        axis.plot(
            x_positions[:8], configs.calibration_diagonal[:8],
            color='black', linestyle='--', linewidth=0.9, alpha=0.55,
        )
        axis.set_yscale('log', base=2)
        axis.set_yticks(configs.calibration_ticks)
        axis.set_yticklabels([str(tick) for tick in configs.calibration_ticks], fontsize=8)
        axis.yaxis.set_minor_locator(mticker.NullLocator())
        axis.set_ylim(*configs.calibration_y_limits)
        axis.set_xlim(-0.6, len(configs.calibration_bin_labels) - 0.4)
        axis.set_xticks(x_positions)
        axis.set_xticklabels(configs.calibration_bin_labels, fontsize=8)
        axis.set_title(label, fontsize=9.5, fontweight='bold', pad=3)
        axis.grid(axis='y', linestyle=':', alpha=0.20, which='major')

    for count_axis in count_axes:
        count_axis.bar(
            x_positions, pooled_counts, color='#aaaaaa', edgecolor='white',
            linewidth=0.4, width=0.75,
        )
        for index, count in enumerate(pooled_counts):
            if count > 0:
                count_axis.text(
                    index, count, f'{int(count):,}', ha='center', va='bottom',
                    fontsize=6.5, color='dimgray',
                )
        count_axis.set_xlim(-0.6, len(configs.calibration_bin_labels) - 0.4)
        count_axis.set_xticks(x_positions)
        count_axis.set_xticklabels([])
        count_axis.tick_params(axis='x', which='both', bottom=False)
        count_axis.set_yticks([])
        for spine in count_axis.spines.values():
            spine.set_visible(False)
        count_axis.spines['bottom'].set_visible(True)
        count_axis.set_title('Sample count per bin', fontsize=8.5, pad=12)

    figure.text(0.5, 0.055, 'Actual SP bin', ha='center', va='center', fontsize=10.5, fontweight='bold')
    figure.text(0.04, 0.52, 'Predicted SP bin', ha='center', va='center', rotation=90, fontsize=10.5, fontweight='bold')
    legend_handles = [
        plt.Line2D([0], [0], color='black', linestyle='--', linewidth=0.9, alpha=0.55, label='y = x'),
        Patch(
            facecolor='#4caf50', alpha=0.40, edgecolor='none',
            label='±1 Fibonacci step (practically correct)',
        ),
    ]
    figure.legend(
        handles=legend_handles, loc='lower center', bbox_to_anchor=(0.5, 0.0),
        ncol=2, fontsize=9, frameon=False,
    )
    figure.suptitle('Full distribution of actual-vs-predicted SP', fontsize=10.5, fontweight='bold')
    return save_figure(figure, configs.calibration_name)


def run(force_recompute_stats: bool = False):
    configs.ensure_result_directories()
    rq1_summary, rankings, selection = load_required_stats(force_recompute_stats=force_recompute_stats)
    accuracy_path = plot_accuracy_spread(rq1_summary)
    rank_path = plot_rank_boxplot(rankings, selection)
    calibration_path = plot_calibration(selection)
    return {
        'accuracy_spread': accuracy_path,
        'rank_boxplot': rank_path,
        'calibration': calibration_path,
    }
