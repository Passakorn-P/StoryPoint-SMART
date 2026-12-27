# ==================================================================
# stats.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Statistical analysis, results aggregation, and generation 
#            of manuscript tables for evaluation metrics.
# ==================================================================

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import configs
    from . import experiments as experiment_helpers
else:
    import configs
    import experiments as experiment_helpers


@lru_cache(maxsize=1)
def require_r_dependencies():
    try:
        import rpy2.robjects as robjects
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.packages import importr
    except ImportError as error:
        raise RuntimeError('rpy2 and the R WRS package are required for the stats stage.') from error
    try:
        wrs = importr('WRS')
    except Exception as error:
        raise RuntimeError('R package WRS is required for the stats stage.') from error
    return robjects, numpy2ri, wrs


def load_results(results_dir: Path | None = None) -> pd.DataFrame:
    results_dir = Path(results_dir or configs.estimation_dir)
    summary_path = results_dir / '__summary_all.parquet'
    if summary_path.exists():
        df = pd.read_parquet(summary_path)
    else:
        dfs = [pd.read_parquet(path) for path in sorted(results_dir.glob('**/*.parquet')) if not path.name.startswith('__')]
        if not dfs:
            raise FileNotFoundError(f'No experiment parquet files found under {results_dir}')
        df = pd.concat(dfs, ignore_index=True)
    required = ['actual', 'predicted', 'dataset', 'run', 'extractor', 'model']
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError('Experiment results are missing required columns: ' + ', '.join(missing))
    if 'pipeline' not in df.columns:
        df['pipeline'] = df.apply(lambda row: experiment_helpers.pipeline_label(row['extractor'], row['model']), axis=1)
    if 'rep' not in df.columns:
        df['rep'] = 1
    df['dataset'] = df['dataset'].astype(str)
    df['pipeline'] = df['pipeline'].astype(str)
    df['extractor'] = df['extractor'].astype(str)
    df['model'] = df['model'].astype(str)
    df['run'] = df['run'].astype(int)
    df['rep'] = df['rep'].astype(int)
    df = df.groupby(['dataset', 'pipeline', 'run'], group_keys=False)
    df['pipeline'] = df['pipeline'].str.replace(r'^L', 'X', regex=True)
    return df[['id', 'actual', 'predicted', 'dataset', 'run', 'rep', 'extractor', 'model', 'pipeline'] if 'id' in df.columns else ['actual', 'predicted', 'dataset', 'run', 'rep', 'extractor', 'model', 'pipeline']]


def validate_results(df: pd.DataFrame, expected_pipeline_count: int | None = None, expected_runs: int | None = None) -> dict:
    issues = []
    if expected_pipeline_count is None:
        expected_pipeline_count = len(configs.text_pipeline_names()) + len(configs.seq_pipelines)
    if expected_runs is None:
        expected_runs = configs.n_runs
    pipelines = sorted(df['pipeline'].unique())
    if len(pipelines) != expected_pipeline_count:
        issues.append(f'Expected {expected_pipeline_count} pipelines but found {len(pipelines)}.')
    if df['run'].nunique() != expected_runs:
        issues.append(f'Expected {expected_runs} runs but found {df["run"].nunique()}.')
    if df['predicted'].isna().any():
        issues.append('NaN predictions detected.')
    per_dataset = df.groupby(['dataset', 'pipeline'])['run'].nunique()
    if not per_dataset.empty and (per_dataset != expected_runs).any():
        issues.append('Incomplete dataset/pipeline run coverage detected.')
    return {'issues': issues, 'datasets': int(df['dataset'].nunique()), 'pipelines': int(len(pipelines)), 'runs': int(df['run'].nunique())}


def validate_full_coverage(df: pd.DataFrame) -> None:
    expected_datasets = set(configs.datasets)
    expected_pipelines = set(configs.text_pipeline_names() + configs.deep_baseline_order)
    expected_runs = set(range(1, configs.n_runs + 1))
    expected_rep = configs.n_reps

    issues = []

    actual_datasets = set(df['dataset'].unique())
    missing_datasets = sorted(expected_datasets - actual_datasets)
    if missing_datasets:
        issues.append(f'Missing {len(missing_datasets)} dataset(s): {missing_datasets}')

    actual_pipelines = set(df['pipeline'].unique())
    missing_pipelines = sorted(expected_pipelines - actual_pipelines)
    if missing_pipelines:
        issues.append(f'Missing {len(missing_pipelines)} pipeline(s) (first 5: {missing_pipelines[:5]})')

    actual_runs = set(int(r) for r in df['run'].unique())
    missing_runs = sorted(expected_runs - actual_runs)
    if missing_runs:
        issues.append(f'Missing run(s): {missing_runs}')

    if 'rep' in df.columns:
        actual_reps = set(int(r) for r in df['rep'].unique())
        if expected_rep not in actual_reps:
            issues.append(f'Missing rep={expected_rep}')

    if 'predicted' in df.columns and df['predicted'].isna().any():
        n_nan = int(df['predicted'].isna().sum())
        issues.append(f'NaN predictions detected: {n_nan} row(s)')

    coverage = df.groupby(['dataset', 'pipeline', 'run']).size()
    expected_coverage_count = len(configs.datasets) * len(expected_pipelines) * configs.n_runs
    if len(coverage) < expected_coverage_count:
        issues.append(
            f'Incomplete Cartesian coverage: {len(coverage)} of {expected_coverage_count} '
            f'(dataset \u00d7 pipeline \u00d7 run) combinations present'
        )

    if issues:
        raise ValueError(
            'Incomplete results coverage; refusing to generate publication outputs:\n'
            + '\n'.join(f'  - {issue}' for issue in issues)
        )


def ae_array(actual, predicted):
    return np.abs(np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float))


def mdae_value(ae_values):
    return float(np.median(ae_values))


def smape_array(actual, predicted):
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual_array) + np.abs(predicted_array)
    values = np.zeros_like(actual_array)
    mask = denominator != 0
    values[mask] = 2.0 * np.abs(actual_array[mask] - predicted_array[mask]) / denominator[mask] * 100.0
    return values


def smape_value(actual, predicted):
    values = smape_array(actual, predicted)
    return float(np.mean(values)) if len(values) else 0.0


def le_array(actual, predicted):
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    return np.log1p(actual_array) - np.log1p(np.maximum(predicted_array, 0.0))


def lsd_value(actual, predicted):
    residual = le_array(actual, predicted)
    if len(residual) <= 1:
        return 0.0
    variance = float(np.var(residual))
    return float(np.sqrt(np.sum((residual - (-variance / 2.0)) ** 2) / (len(residual) - 1)))


def build_run_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = df.groupby(['dataset', 'pipeline', 'run', 'rep', 'extractor', 'model'])
    for (dataset_name, pipeline_name, run_number, rep_number, extractor, model_name), group in grouped:
        actual = group['actual'].to_numpy(dtype=float)
        predicted = group['predicted'].to_numpy(dtype=float)
        ae_values = ae_array(actual, predicted)
        rows.append(
            {
                'dataset': dataset_name,
                'pipeline': pipeline_name,
                'family': experiment_helpers.family_from_pipeline(pipeline_name),
                'smart_code': experiment_helpers.smart_code_from_pipeline(pipeline_name),
                'extractor': extractor,
                'model': model_name,
                'run': int(run_number),
                'rep': int(rep_number),
                'mae': float(np.mean(ae_values)),
                'mdae': mdae_value(ae_values),
                'smape': smape_value(actual, predicted),
                'lsd': lsd_value(actual, predicted),
            }
        )
    return pd.DataFrame(rows)


def build_mean_metrics(run_metrics: pd.DataFrame) -> pd.DataFrame:
    numeric = ['mae', 'mdae', 'smape', 'lsd']
    grouped = run_metrics.groupby(
        ['dataset', 'pipeline', 'family', 'smart_code', 'extractor', 'model'],
        dropna=False,
    )[numeric].mean().reset_index()
    for metric_name in numeric:
        grouped[f'rank_{metric_name}'] = grouped.groupby('dataset')[metric_name].rank(method='average', ascending=True)
    grouped['mean_rank'] = grouped[[f'rank_{metric_name}' for metric_name in numeric]].mean(axis=1)
    return grouped


def build_pooled_results(df: pd.DataFrame) -> dict[str, dict[str, dict]]:
    pooled = {}
    for (dataset_name, pipeline_name), group in df.groupby(['dataset', 'pipeline']):
        actual = group['actual'].to_numpy(dtype=float)
        predicted = group['predicted'].to_numpy(dtype=float)
        run_metrics = []
        for _, run_group in group.groupby('run'):
            run_actual = run_group['actual'].to_numpy(dtype=float)
            run_predicted = run_group['predicted'].to_numpy(dtype=float)
            run_ae = ae_array(run_actual, run_predicted)
            run_metrics.append(
                {
                    'mae': float(np.mean(run_ae)),
                    'mdae': mdae_value(run_ae),
                    'smape': smape_value(run_actual, run_predicted),
                    'lsd': lsd_value(run_actual, run_predicted),
                }
            )
        pooled.setdefault(dataset_name, {})[pipeline_name] = {
            'AE': ae_array(actual, predicted),
            'SPE': smape_array(actual, predicted),
            'LE': le_array(actual, predicted),
            'mae': float(np.mean([row['mae'] for row in run_metrics])),
            'mdae': float(np.mean([row['mdae'] for row in run_metrics])),
            'smape': float(np.mean([row['smape'] for row in run_metrics])),
            'lsd': float(np.mean([row['lsd'] for row in run_metrics])),
            'family': experiment_helpers.family_from_pipeline(pipeline_name),
            'smart_code': experiment_helpers.smart_code_from_pipeline(pipeline_name),
        }
    return pooled


def brunner_munzel(values_a, values_b):
    _, numpy2ri, wrs = require_r_dependencies()
    result = wrs.bprm(numpy2ri.py2rpy(np.asarray(values_a, dtype=float)), numpy2ri.py2rpy(np.asarray(values_b, dtype=float)))
    p_value = float(result.rx2('p.value')[0])
    return 1.0 if math.isnan(p_value) else p_value


def cliff_delta(values_a, values_b):
    _, numpy2ri, wrs = require_r_dependencies()
    try:
        result = wrs.bmp(numpy2ri.py2rpy(np.asarray(values_a, dtype=float)), numpy2ri.py2rpy(np.asarray(values_b, dtype=float)))
        delta = float(result.rx2('dhat')[0])
    except Exception:
        result = wrs.cid(numpy2ri.py2rpy(np.asarray(values_a, dtype=float)), numpy2ri.py2rpy(np.asarray(values_b, dtype=float)))
        delta = float(result.rx2('dhat')[0]) if 'dhat' in result.names else float(result.rx2('CI')[0])
    return 0.0 if math.isnan(delta) else delta


def pair_chunk_worker(dataset_name: str, pair_chunk: list[tuple[str, str]], dataset_pool: dict[str, dict]):
    rows = []
    for pipeline_a, pipeline_b in pair_chunk:
        left = dataset_pool[pipeline_a]
        right = dataset_pool[pipeline_b]
        diff_ae = np.abs(left['AE'] - right['AE']).sum() > 1e-6
        diff_spe = np.abs(left['SPE'] - right['SPE']).sum() > 1e-6
        diff_le = np.abs(left['LE'] - right['LE']).sum() > 1e-6
        p_ae = brunner_munzel(left['AE'], right['AE']) if diff_ae else 1.0
        d_ae = cliff_delta(left['AE'], right['AE']) if diff_ae else 0.0
        p_spe = brunner_munzel(left['SPE'], right['SPE']) if diff_spe else 1.0
        d_spe = cliff_delta(left['SPE'], right['SPE']) if diff_spe else 0.0
        p_le = brunner_munzel(left['LE'], right['LE']) if diff_le else 1.0
        d_le = cliff_delta(left['LE'], right['LE']) if diff_le else 0.0
        rows.append({'dataset': dataset_name, 'pipeline_a': pipeline_a, 'pipeline_b': pipeline_b, 'p_value_ae': p_ae, 'cliff_delta_ae': d_ae, 'p_value_spe': p_spe, 'cliff_delta_spe': d_spe, 'p_value_le': p_le, 'cliff_delta_le': d_le, 'mae_a': left['mae'], 'mdae_a': left['mdae'], 'smape_a': left['smape'], 'lsd_a': left['lsd'], 'mae_b': right['mae'], 'mdae_b': right['mdae'], 'smape_b': right['smape'], 'lsd_b': right['lsd']})
        rows.append({'dataset': dataset_name, 'pipeline_a': pipeline_b, 'pipeline_b': pipeline_a, 'p_value_ae': p_ae, 'cliff_delta_ae': -d_ae, 'p_value_spe': p_spe, 'cliff_delta_spe': -d_spe, 'p_value_le': p_le, 'cliff_delta_le': -d_le, 'mae_a': right['mae'], 'mdae_a': right['mdae'], 'smape_a': right['smape'], 'lsd_a': right['lsd'], 'mae_b': left['mae'], 'mdae_b': left['mdae'], 'smape_b': left['smape'], 'lsd_b': left['lsd']})
    return rows


def compute_raw_pairwise(df: pd.DataFrame, checkpoint_dir: Path | None = None) -> pd.DataFrame:
    n_workers = max(1, configs.n_workers)
    pooled = build_pooled_results(df)
    checkpoint_dir = Path(checkpoint_dir or configs.scratch_dir / 'raw_pairwise_by_dataset')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dataset_dfs = []
    dataset_names = sorted(pooled)
    for dataset_index, dataset_name in enumerate(dataset_names, start=1):
        dataset_pool = pooled[dataset_name]
        pipelines = sorted(dataset_pool)
        pairs = list(combinations(pipelines, 2))
        checkpoint_path = checkpoint_dir / f'{dataset_name}.parquet'
        expected_rows = len(pipelines) * (len(pipelines) - 1)
        checkpoint = None
        if checkpoint_path.exists():
            try:
                checkpoint = pd.read_parquet(checkpoint_path)
                observed_pairs = set(zip(checkpoint['pipeline_a'], checkpoint['pipeline_b']))
                checkpoint_valid = (
                    len(checkpoint) == expected_rows
                    and set(checkpoint['dataset']) == {dataset_name}
                    and len(observed_pairs) == expected_rows
                    and all(left != right for left, right in observed_pairs)
                    and set(checkpoint['pipeline_a']) == set(pipelines)
                    and set(checkpoint['pipeline_b']) == set(pipelines)
                )
            except (KeyError, OSError, ValueError):
                checkpoint_valid = False
            if checkpoint_valid and checkpoint is not None:
                print(
                    f'[stats] Resuming dataset {dataset_index}/{len(dataset_names)}: '
                    f'{dataset_name} (checkpoint complete)',
                    flush=True,
                )
                dataset_dfs.append(checkpoint)
                continue
            print(f'[stats] Ignoring incomplete checkpoint: {checkpoint_path}', flush=True)
        print(
            f'[stats] Pairwise tests for dataset {dataset_index}/{len(dataset_names)}: '
            f'{dataset_name} ({len(pairs)} pipeline pairs)',
            flush=True,
        )
        if not pairs:
            continue
        dataset_rows = []
        if n_workers == 1 or len(pairs) <= 1:
            dataset_rows.extend(pair_chunk_worker(dataset_name, pairs, dataset_pool))
        else:
            chunk_size = max(1, len(pairs) // n_workers)
            chunks = [pairs[index:index + chunk_size] for index in range(0, len(pairs), chunk_size)]
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = [executor.submit(pair_chunk_worker, dataset_name, chunk, dataset_pool) for chunk in chunks]
                for future in futures:
                    dataset_rows.extend(future.result())
        dataset_df = pd.DataFrame(dataset_rows)
        temporary_path = checkpoint_path.with_suffix('.tmp.parquet')
        dataset_df.to_parquet(temporary_path, index=False)
        temporary_path.replace(checkpoint_path)
        dataset_dfs.append(dataset_df)
        print(f'[stats] Completed and saved dataset: {dataset_name}', flush=True)
    return pd.concat(dataset_dfs, ignore_index=True) if dataset_dfs else pd.DataFrame()


def apply_wtl(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    metric_map = {'mae': ('p_value_ae', 'cliff_delta_ae'), 'mdae': ('p_value_ae', 'cliff_delta_ae'), 'smape': ('p_value_spe', 'cliff_delta_spe'), 'lsd': ('p_value_le', 'cliff_delta_le')}
    for metric_name in configs.metric_names:
        p_column, d_column = metric_map[metric_name]
        significant = (df[p_column] < configs.p_threshold) & (df[d_column].abs() >= configs.cliff_delta_threshold)
        wins = significant & (df[f'{metric_name}_a'] < df[f'{metric_name}_b'])
        losses = significant & (df[f'{metric_name}_a'] > df[f'{metric_name}_b'])
        df[f'w_{metric_name}'] = wins.astype(int)
        df[f't_{metric_name}'] = (~(wins | losses)).astype(int)
        df[f'l_{metric_name}'] = losses.astype(int)
        df[f'wl_{metric_name}'] = df[f'w_{metric_name}'] - df[f'l_{metric_name}']
    return df


def build_rq1_summary(wtl_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pipeline_name, group in wtl_df.groupby('pipeline_a'):
        row = {'pipeline': pipeline_name, 'family': experiment_helpers.family_from_pipeline(pipeline_name), 'smart_code': experiment_helpers.smart_code_from_pipeline(pipeline_name)}
        total_wl = 0
        for metric_name in configs.metric_names:
            row[f'{metric_name}_w'] = int(group[f'w_{metric_name}'].sum())
            row[f'{metric_name}_t'] = int(group[f't_{metric_name}'].sum())
            row[f'{metric_name}_l'] = int(group[f'l_{metric_name}'].sum())
            row[f'{metric_name}_wl'] = int(group[f'wl_{metric_name}'].sum())
            total_wl += row[f'{metric_name}_wl']
        row['total_wl'] = int(total_wl)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['family', 'pipeline']).reset_index(drop=True)


def build_rq2_selection(mean_metrics: pd.DataFrame) -> dict:
    overall = mean_metrics.groupby(['pipeline', 'family'])['mean_rank'].mean().reset_index().sort_values('mean_rank')
    top_gbm = overall[overall['family'] == 'GBM'].head(configs.rq2_top_n)['pipeline'].tolist()
    top_svr = overall[overall['family'] == 'SVR'].head(configs.rq2_top_n)['pipeline'].tolist()
    selected = top_gbm + top_svr + configs.deep_baseline_order
    rank_df = mean_metrics[mean_metrics['pipeline'].isin(selected)].copy()
    rank_df['selection_group'] = rank_df['pipeline'].map(lambda name: 'gbm' if name in top_gbm else 'svr' if name in top_svr else 'seq')
    return {'top_gbm': top_gbm, 'top_svr': top_svr, 'selected_pipelines': selected, 'rank_df': rank_df}


def build_variant_summary(rq1_summary: pd.DataFrame) -> pd.DataFrame:
    text_summary = rq1_summary[rq1_summary['family'].isin(configs.conventional_family_order)].copy()
    variant_rows = []
    all_variants = [(axis_key, code, configs.smart_axis_maps[axis_key][code]) for axis_key in ['x', 'y', 'z'] for code in configs.smart_axis_order[axis_key]]
    axis_positions = {'x': 0, 'y': 1, 'z': 2}
    for axis_key, code, label in all_variants:
        row = {'axis': axis_key, 'code': code, 'label': label}
        for family in configs.conventional_family_order:
            family_rows = text_summary[text_summary['family'] == family].copy()
            if family_rows.empty:
                row[f'{family}_rank_mean'] = np.nan
                row[f'{family}_rank_sd'] = np.nan
                row[f'{family}_top'] = 0
                row[f'{family}_bottom'] = 0
                continue
            ranks = []
            for metric_name in configs.metric_names:
                scored_variants = []
                for other_axis, other_code, _ in all_variants:
                    pos = axis_positions[other_axis]
                    mask = family_rows['smart_code'].apply(lambda value, pos=pos, check=other_code: value is not None and value[pos] == check)
                    scored_variants.append(((other_axis, other_code), float(family_rows.loc[mask, f'{metric_name}_wl'].mean())))
                scored_variants.sort(key=lambda item: item[1], reverse=True)
                for rank_position, ((rank_axis, rank_code), _) in enumerate(scored_variants, start=1):
                    if rank_axis == axis_key and rank_code == code:
                        ranks.append(rank_position)
                        break
            rank_values = np.asarray(ranks, dtype=float)
            row[f'{family}_rank_mean'] = float(rank_values.mean()) if len(rank_values) else np.nan
            row[f'{family}_rank_sd'] = float(rank_values.std(ddof=1)) if len(rank_values) > 1 else 0.0
            top_count = max(1, int(len(family_rows) * 0.1))
            ranked_rows = family_rows.sort_values('total_wl', ascending=False)
            top_pipelines = set(ranked_rows.head(top_count)['pipeline'])
            bottom_pipelines = set(ranked_rows.tail(top_count)['pipeline'])
            pos = axis_positions[axis_key]
            matching = set(family_rows[family_rows['smart_code'].apply(lambda value, pos=pos, check=code: value is not None and value[pos] == check)]['pipeline'])
            row[f'{family}_top'] = len(matching & top_pipelines)
            row[f'{family}_bottom'] = len(matching & bottom_pipelines)
        variant_rows.append(row)
    return pd.DataFrame(variant_rows)


def format_signed_mean_sd(values: np.ndarray) -> str:
    if len(values) == 0:
        return '--'
    return f'{float(values.mean()):+.0f} $\\pm$ {float(values.std(ddof=1)) if len(values) > 1 else 0.0:.0f}'


def build_table_r1(rq1_summary: pd.DataFrame) -> str:
    lines = ['\\begin{tabular}{l r r r r r}', '\\toprule', 'Prediction model or pipeline & N & MAE net wins & MdAE net wins & sMAPE net wins & LSD net wins \\\\', '\\midrule']
    for family in configs.conventional_family_order:
        family_rows = rq1_summary[rq1_summary['family'] == family]
        cells = [format_signed_mean_sd(family_rows[f'{metric_name}_wl'].to_numpy(dtype=float)) for metric_name in configs.metric_names]
        lines.append(f'{family} & {len(family_rows)} & ' + ' & '.join(cells) + ' \\\\')
    lines.append('\\midrule')
    baseline_labels = {'ROBERTA_BiLSTM': 'RoBERTa$\\times$BiLSTM', 'ROBERTA_LDRNN': 'RoBERTa$\\times$LD-RNN', 'WORD2VEC_BiLSTM': 'Word2Vec$\\times$BiLSTM', 'WORD2VEC_LDRNN': 'Word2Vec$\\times$LD-RNN'}
    for baseline in configs.deep_baseline_order:
        subset = rq1_summary[rq1_summary['pipeline'] == baseline]
        if subset.empty:
            continue
        row = subset.iloc[0]
        lines.append(f"{baseline_labels[baseline]} & 1 & {int(row['mae_wl']):+d} & {int(row['mdae_wl']):+d} & {int(row['smape_wl']):+d} & {int(row['lsd_wl']):+d}" + r' \\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    return '\n'.join(lines)


def build_table_r3(variant_summary: pd.DataFrame) -> str:
    lines = ['\\begin{tabular}{l ' + ' '.join(['r r' for _ in configs.conventional_family_order]) + ' ' + ' '.join(['c' for _ in configs.conventional_family_order]) + '}', '\\toprule', 'Variant & ' + ' & '.join([f'\\multicolumn{{2}}{{c}}{{{family}}}' for family in configs.conventional_family_order]) + ' & ' + ' & '.join(configs.conventional_family_order) + ' \\\\', '\\midrule']
    for axis_key in ['x', 'y', 'z']:
        axis_rows = variant_summary[variant_summary['axis'] == axis_key]
        for _, row in axis_rows.iterrows():
            rank_cells = []
            count_cells = []
            for family in configs.conventional_family_order:
                rank_cells.append(f"{row[f'{family}_rank_mean']:.1f} & {row[f'{family}_rank_sd']:.1f}")
                count_cells.append(f"{int(row[f'{family}_top'])}/{int(row[f'{family}_bottom'])}")
            lines.append(f"{row['label']} & " + ' & '.join(rank_cells) + ' & ' + ' & '.join(count_cells) + ' \\\\')
        if axis_key != 'z':
            lines.append('\\midrule')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    return '\n'.join(lines)


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding=configs.default_encoding)


def save_selection(path: Path, selection: dict) -> None:
    payload = {key: value for key, value in selection.items() if key != 'rank_df'}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding=configs.default_encoding)


def run():
    configs.ensure_result_directories()
    results = load_results(configs.estimation_dir)
    validate_full_coverage(results)
    run_metrics_path = configs.stats_dir / configs.run_metrics_name
    mean_metrics_path = configs.stats_dir / configs.mean_metrics_name
    raw_pairwise_path = configs.stats_dir / configs.raw_pairwise_name
    raw_with_wtl_path = configs.stats_dir / configs.raw_with_wtl_name
    rq1_summary_path = configs.stats_dir / configs.rq1_summary_name
    rq2_rankings_path = configs.stats_dir / configs.rq2_rankings_name
    rq2_selection_path = configs.stats_dir / configs.rq2_selection_name
    rq3_variant_summary_path = configs.stats_dir / configs.rq3_variant_summary_name
    table_r1_path = configs.stats_dir / configs.table_r1_name
    table_r3_path = configs.stats_dir / configs.table_r3_name
    run_metrics = build_run_metrics(results)
    run_metrics.to_parquet(run_metrics_path, index=False)
    mean_metrics = build_mean_metrics(run_metrics)
    mean_metrics.to_parquet(mean_metrics_path, index=False)
    raw_pairwise = compute_raw_pairwise(results)
    raw_pairwise.to_parquet(raw_pairwise_path, index=False)
    raw_with_wtl = apply_wtl(raw_pairwise)
    raw_with_wtl.to_parquet(raw_with_wtl_path, index=False)
    rq1_summary = build_rq1_summary(raw_with_wtl)
    rq1_summary.to_parquet(rq1_summary_path, index=False)
    selection = build_rq2_selection(mean_metrics)
    selection['rank_df'].to_parquet(rq2_rankings_path, index=False)
    save_selection(rq2_selection_path, selection)
    variant_summary = build_variant_summary(rq1_summary)
    variant_summary.to_parquet(rq3_variant_summary_path, index=False)
    save_text(table_r1_path, build_table_r1(rq1_summary))
    save_text(table_r3_path, build_table_r3(variant_summary))
    return {'run_metrics_file': str(run_metrics_path), 'mean_metrics_file': str(mean_metrics_path), 'raw_pairwise_file': str(raw_pairwise_path), 'raw_with_wtl_file': str(raw_with_wtl_path), 'rq1_summary_file': str(rq1_summary_path), 'rq2_rankings_file': str(rq2_rankings_path), 'rq2_selection_file': str(rq2_selection_path), 'rq3_variant_summary_file': str(rq3_variant_summary_path), 'table_r1_file': str(table_r1_path), 'table_r3_file': str(table_r3_path)}
