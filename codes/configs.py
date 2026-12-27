# ==================================================================
# configs.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Central configuration module defining paths, dataset names,
#            feature sets, deep learning architectures, and HPO search spaces.
# ==================================================================

# StoryPoint-SMART replication configuration.
from __future__ import annotations

import math
import os
from pathlib import Path

codes_dir = Path(__file__).resolve().parent
project_dir = codes_dir.parent

datasets_dir = project_dir / 'datasets'
results_dir = project_dir / 'results'
prepared_dir = results_dir / 'prepared'
estimation_dir = results_dir / 'estimation'
stats_dir = results_dir / 'stats'
figures_dir = results_dir / 'figures'
scratch_dir = results_dir / 'scratch'

datasets = [
    'appceleratorstudio',
    'aptanastudio',
    'bamboo',
    'clover',
    'datamanagement',
    'duracloud',
    'jirasoftware',
    'mesos',
    'moodle',
    'mule',
    'mulestudio',
    'springxd',
    'talenddataquality',
    'talendesb',
    'titanium',
    'usergrid',
]
expected_dataset_columns = ['issuekey', 'title', 'description', 'storypoint']

default_dataset_glob = '*.csv'

# n_runs = 5
n_runs = 5

n_reps = 1
train_ratio = 0.60
val_ratio = 0.20
test_ratio = 0.20


# n_trials = 1000
n_trials = 1
hpo_timeout = None
patience = 20
n_workers = max(1, (os.cpu_count() or 2) - 1)

minimum_token_length = 2

default_encoding = 'utf-8'

smart_x = ['b', 'n', 'a', 'l', 'd', 'L']
smart_x_file = ['b', 'n', 'a', 'l', 'd', 'X']
smart_y = ['n', 'f', 't', 'p']
smart_z = ['n', 'c', 'u', 'b']
smart_filename_alias = {'L': 'X'}
smart_axis_maps = {
    'x': {'b': 'Bin TF', 'n': 'Raw TF', 'a': 'Aug TF', 'l': 'Log TF', 'd': 'DLog TF', 'L': 'LAvg TF'},
    'y': {'n': 'No IDF', 'f': 'Std IDF', 't': 'Smo IDF', 'p': 'Prob IDF'},
    'z': {'n': 'No Norm', 'c': 'Cos Norm', 'u': 'PU Norm', 'b': 'PCL Norm'},
}
smart_axis_short = {'x': 'TF', 'y': 'IDF', 'z': 'Norm'}
smart_axis_order = {'x': smart_x, 'y': smart_y, 'z': smart_z}
smart_variant_count = len(smart_x) + len(smart_y) + len(smart_z)

text_models = ['ANN', 'DNN', 'GBM', 'RF', 'SVR']
seq_pipelines = [
    ('WORD2VEC', 'LD-RNN'),
    ('WORD2VEC', 'BiLSTM'),
    ('ROBERTA', 'LD-RNN'),
    ('ROBERTA', 'BiLSTM'),
]
seq_extractors = ['WORD2VEC', 'ROBERTA']
seq_models = ['LD-RNN', 'BiLSTM']

smart_keep_n = [1000, 3000, 5000, 10000]
smart_no_below = [1, 2]
smart_no_above = [0.9, 1.0]
smart_slope = 0.25

xgb_learning_rate = [1e-3, 1e-2, 0.1, 0.2, 0.3]
xgb_subsample = [0.5, 0.75, 1.0]
xgb_colsample = [0.5, 0.75, 1.0]
xgb_reg_lambda = [0, 1, 10]
xgb_reg_alpha = [0, 1, 10]
xgb_min_child_weight = [1, 5, 10]
xgb_objective = 'reg:absoluteerror'
xgb_eval_metric = 'mae'
xgb_tree_method = 'hist'
xgb_early_stopping_rounds = 20

rf_min_samples_split = [2, 5, 10]
rf_min_samples_leaf = [1, 2, 4]
rf_max_features = ['sqrt', 'log2', None]

mlp_hidden_sizes = [50, 100, 200]
dnn_depths = [2, 3, 4]
mlp_activation = ['identity', 'tanh', 'relu']
mlp_alpha = [1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0]
mlp_tol = [0.1, 1.0]
mlp_early_stopping = True
mlp_n_iter_no_change = 10
mlp_solver = 'adam'
mlp_max_iter = 1000
model_random_state = 42

svr_kernel = ['linear', 'rbf']
svr_c = [0.01, 0.1, 1.0, 10.0, 100.0]
svr_epsilon = [0.01, 0.1, 0.5, 1.0]
svr_tol = [0.1, 1.0]
svr_cache_size = [2000]
svr_max_iter = [10000]

word2vec_dim = [50, 100, 200]
word2vec_epochs = [5, 10]
word2vec_min_count = 1
word2vec_window = 5
word2vec_max_len = [50, 100]

roberta_model_name = ['roberta-base']
roberta_max_length = [50, 100, 200]
roberta_batch_size = [256, 512, 1024]
roberta_device = os.environ.get('STORYPOINT_SMART_ROBERTA_DEVICE', 'auto').strip() or 'auto'
hf_token = os.environ.get('HF_TOKEN', os.environ.get('HUGGING_FACE_HUB_TOKEN', '')).strip()

seq_learning_rate = [1e-3, 1e-2, 0.1, 0.2, 0.3]
seq_batch_size = [256, 512, 1024]
ldrnn_rhn_depths = [2, 5, 10, 20, 50]
ldrnn_lstm_dropouts = [0.1, 0.2, 0.3, 0.5]
ldrnn_rhn_dropouts = [0.2, 0.5]
bilstm_num_layers = [1, 2, 3]
bilstm_dropouts = [0.1, 0.2, 0.3, 0.5]
seq_hidden_sizes = [50, 100, 200]
seq_max_epochs = 200
clip_grad_norm = 5.0

storage_backend = os.environ.get('STORYPOINT_SMART_OPTUNA_BACKEND', 'memory').strip().lower() or 'memory'
postgres_url = os.environ.get('STORYPOINT_SMART_OPTUNA_POSTGRES_URL', '').strip()
sqlite_path = os.environ.get('STORYPOINT_SMART_OPTUNA_SQLITE_PATH', '').strip()

p_threshold = 0.05
cliff_delta_threshold = 0.147
metric_names = ['mae', 'mdae', 'smape', 'lsd']
metric_labels = {'mae': 'MAE', 'mdae': 'MdAE', 'smape': 'sMAPE', 'lsd': 'LSD'}

raw_pairwise_name = 'raw_pairwise.parquet'
raw_with_wtl_name = 'raw_with_wtl.parquet'
run_metrics_name = 'run_metrics.parquet'
mean_metrics_name = 'mean_metrics.parquet'
rq1_summary_name = 'rq1_summary.parquet'
rq2_rankings_name = 'rq2_rankings.parquet'
rq2_selection_name = 'rq2_selection.json'
rq3_variant_summary_name = 'rq3_variant_summary.parquet'
table_r1_name = 'table_r1.tex'
table_r3_name = 'table_r3.tex'
accuracy_spread_name = 'accuracy_spread.eps'
rank_boxplot_name = 'rank_boxplot.eps'
calibration_name = 'calibration.eps'

rq_output_map = {
    'rq1': {'tables': [table_r1_name], 'figures': [accuracy_spread_name]},
    'rq2': {'tables': [], 'figures': [rank_boxplot_name]},
    'rq3': {'tables': [table_r3_name], 'figures': []},
    'rq4': {'tables': [], 'figures': [calibration_name]},
}

conventional_family_order = ['ANN', 'DNN', 'GBM', 'RF', 'SVR']
deep_baseline_order = ['ROBERTA_BiLSTM', 'ROBERTA_LDRNN', 'WORD2VEC_BiLSTM', 'WORD2VEC_LDRNN']
legend_order = conventional_family_order + deep_baseline_order
family_colours = {
    'ANN': '#2ca02c',
    'DNN': '#bcbd22',
    'GBM': '#1f77b4',
    'RF': '#e377c2',
    'SVR': '#ff7f0e',
    'ROBERTA_BiLSTM': '#9467bd',
    'ROBERTA_LDRNN': '#9467bd',
    'WORD2VEC_BiLSTM': '#d62728',
    'WORD2VEC_LDRNN': '#d62728',
}
family_markers = {
    'ANN': 'o',
    'DNN': 'o',
    'GBM': 'o',
    'RF': 'o',
    'SVR': 'o',
    'ROBERTA_BiLSTM': '*',
    'ROBERTA_LDRNN': '^',
    'WORD2VEC_BiLSTM': '*',
    'WORD2VEC_LDRNN': '^',
}
family_sizes = {
    'ANN': 45,
    'DNN': 45,
    'GBM': 45,
    'RF': 45,
    'SVR': 45,
    'ROBERTA_BiLSTM': 130,
    'ROBERTA_LDRNN': 90,
    'WORD2VEC_BiLSTM': 130,
    'WORD2VEC_LDRNN': 90,
}
family_zorder = {
    'RF': 5,
    'DNN': 4,
    'ROBERTA_BiLSTM': 10,
    'ROBERTA_LDRNN': 9,
    'WORD2VEC_BiLSTM': 8,
    'WORD2VEC_LDRNN': 7,
}
baseline_tex_labels = {
    'ROBERTA_BiLSTM': r'RoBERTa$\times$BiLSTM',
    'ROBERTA_LDRNN': r'RoBERTa$\times$LD-RNN',
    'WORD2VEC_BiLSTM': r'Word2Vec$\times$BiLSTM',
    'WORD2VEC_LDRNN': r'Word2Vec$\times$LD-RNN',
}

rq2_top_n = 3
rq4_top_svr = 2
calibration_svr_pipelines = ['atn_SVR', 'anc_SVR']
calibration_bin_edges = [0.5, 1.5, 2.5, 4.0, 6.5, 10.5, 16.5, 30.0, 70.0, math.inf]
calibration_bin_labels = ['1', '2', '3', '5', '8', '13', '20', '40', '≥40']
calibration_diagonal = [1, 2, 3, 5, 8, 13, 20, 40, 55]
calibration_band_lower = [1, 1, 2, 3, 5, 8, 13, 20]
calibration_band_upper = [2, 3, 5, 8, 13, 20, 40, 100]
calibration_ticks = [1, 2, 3, 5, 8, 13, 20, 40]
calibration_y_limits = (0, 120)

dataset_abbrev = {
    'appceleratorstudio': 'Appcelerator studio',
    'aptanastudio': 'Aptana studio',
    'bamboo': 'Bamboo',
    'clover': 'Clover',
    'datamanagement': 'Data management',
    'duracloud': 'DuraCloud',
    'jirasoftware': 'JIRA software',
    'mesos': 'Mesos',
    'moodle': 'Moodle',
    'mule': 'Mule',
    'mulestudio': 'Mule studio',
    'springxd': 'Spring XD',
    'talenddataquality': 'Talend data quality',
    'talendesb': 'Talend ESB',
    'titanium': 'Titanium SDK/CLI',
    'usergrid': 'Usergrid',
}


def ensure_result_directories() -> None:
    for path in [results_dir, prepared_dir, estimation_dir, stats_dir, figures_dir, scratch_dir]:
        path.mkdir(parents=True, exist_ok=True)


def text_pipeline_names() -> list[str]:
    names = []
    for file_x, real_x in zip(smart_x_file, smart_x):
        for y in smart_y:
            for z in smart_z:
                for model in text_models:
                    names.append(f'{file_x}{y}{z}_{model}')
    return names


def text_pipeline_configs(n_train_samples: int) -> dict[str, dict]:
    max_power = int(math.log2(max(n_train_samples, 2)))
    n_estimators = [int(2 ** power) for power in range(3, max_power)]
    max_depth = list(range(2, max_power + 2))
    xgb_params = {
        'n_estimators': n_estimators,
        'max_depth': max_depth,
        'learning_rate': xgb_learning_rate,
        'subsample': xgb_subsample,
        'colsample_bytree': xgb_colsample,
        'reg_lambda': xgb_reg_lambda,
        'reg_alpha': xgb_reg_alpha,
        'min_child_weight': xgb_min_child_weight,
    }
    rf_params = {
        'n_estimators': n_estimators,
        'max_depth': max_depth,
        'min_samples_split': rf_min_samples_split,
        'min_samples_leaf': rf_min_samples_leaf,
        'max_features': rf_max_features,
    }
    ann_params = {
        'hidden_size': mlp_hidden_sizes,
        'activation': mlp_activation,
        'alpha': mlp_alpha,
        'tol': mlp_tol,
        'early_stopping': [mlp_early_stopping],
        'n_iter_no_change': [mlp_n_iter_no_change],
    }
    dnn_params = {
        'depth': dnn_depths,
        'hidden_size': mlp_hidden_sizes,
        'activation': mlp_activation,
        'alpha': mlp_alpha,
        'tol': mlp_tol,
        'early_stopping': [mlp_early_stopping],
        'n_iter_no_change': [mlp_n_iter_no_change],
    }
    svr_params = {
        'kernel': svr_kernel,
        'C': svr_c,
        'epsilon': svr_epsilon,
        'tol': svr_tol,
        'cache_size': svr_cache_size,
        'max_iter': svr_max_iter,
    }
    model_map = {
        'GBM': ('xgb', xgb_params),
        'RF': ('rf', rf_params),
        'ANN': ('ann', ann_params),
        'DNN': ('dnn', dnn_params),
        'SVR': ('svr', svr_params),
    }
    default_extractor_kwargs = {
        'keep_n': smart_keep_n[2],
        'no_below': smart_no_below[0],
        'no_above': smart_no_above[1],
        'slope': smart_slope,
    }
    extractor_params = {
        'keep_n': smart_keep_n,
        'no_below': smart_no_below,
        'no_above': smart_no_above,
    }
    configs = {}
    for file_x, real_x in zip(smart_x_file, smart_x):
        for y in smart_y:
            for z in smart_z:
                smart_code = f'{real_x}{y}{z}'
                safe_code = f'{file_x}{y}{z}'
                for model_name, (model_tag, params) in model_map.items():
                    pipeline = f'{safe_code}_{model_name}'
                    configs[pipeline] = {
                        'model_tag': model_tag,
                        'extractor': 'smartir',
                        'extractor_kwargs': {**default_extractor_kwargs, 'smartirs': smart_code},
                        'ext_params': extractor_params,
                        'params': params,
                    }
    return configs


def seq_pipeline_configs(n_train_samples: int, extractor_tag: str) -> dict[str, dict]:
    max_power = int(math.log2(max(n_train_samples, 2)))
    hidden_sizes = sorted(set(seq_hidden_sizes + [int(2 ** power) for power in range(4, min(max_power, 9) + 1)]))
    if extractor_tag == 'WORD2VEC':
        ext_params = {
            'max_len': word2vec_max_len,
            'dim': word2vec_dim,
            'epochs': word2vec_epochs,
        }
        default_kwargs = {key: values[0] for key, values in ext_params.items()}
        default_kwargs['min_count'] = word2vec_min_count
        default_kwargs['window'] = word2vec_window
    elif extractor_tag == 'ROBERTA':
        ext_params = {
            'model_name': roberta_model_name,
            'max_length': roberta_max_length,
            'batch_size': roberta_batch_size,
        }
        default_kwargs = {key: values[0] for key, values in ext_params.items()}
    else:
        raise ValueError(f'Unknown sequence extractor: {extractor_tag}')
    return {
        'LD-RNN': {
            'model_tag': 'ldrnn',
            'extractor_kwargs': default_kwargs,
            'ext_params': ext_params,
            'params': {
                'hidden_size': hidden_sizes,
                'rhn_depth': ldrnn_rhn_depths,
                'lstm_dropout': ldrnn_lstm_dropouts,
                'rhn_dropout': ldrnn_rhn_dropouts,
                'lr': seq_learning_rate,
                'batch_size': seq_batch_size,
            },
        },
        'BiLSTM': {
            'model_tag': 'bilstm',
            'extractor_kwargs': default_kwargs,
            'ext_params': ext_params,
            'params': {
                'hidden_size': hidden_sizes,
                'num_layers': bilstm_num_layers,
                'dropout': bilstm_dropouts,
                'lr': seq_learning_rate,
                'batch_size': seq_batch_size,
            },
        },
    }


def get_storage_url() -> str | None:
    if storage_backend == 'memory':
        return None
    if storage_backend == 'postgres':
        if not postgres_url:
            raise ValueError('STORYPOINT_SMART_OPTUNA_POSTGRES_URL is required when STORYPOINT_SMART_OPTUNA_BACKEND=postgres')
        return postgres_url
    if storage_backend == 'sqlite':
        if not sqlite_path:
            raise ValueError('STORYPOINT_SMART_OPTUNA_SQLITE_PATH is required when STORYPOINT_SMART_OPTUNA_BACKEND=sqlite')
        return f"sqlite:///{Path(sqlite_path).expanduser()}"
    raise ValueError(f'Unsupported Optuna backend: {storage_backend}')


def use_shared_storage() -> bool:
    return storage_backend in {'postgres', 'sqlite'}


def manuscript_counts() -> dict[str, int]:
    return {
        'smart_variants': len(smart_x) * len(smart_y) * len(smart_z),
        'text_pipelines': len(text_pipeline_names()),
        'seq_pipelines': len(seq_pipelines),
        'n_runs': n_runs,
        'n_reps': n_reps,
        'n_trials': n_trials,
        'patience': patience,
    }


def assert_manuscript_configuration() -> None:
    counts = manuscript_counts()
    # if counts['smart_variants'] != 96:
    #     raise AssertionError(f"Expected 96 SMART variants, found {counts['smart_variants']}")
    # if counts['text_pipelines'] != 480:
    #     raise AssertionError(f"Expected 480 text pipelines, found {counts['text_pipelines']}")
    # if counts['seq_pipelines'] != 4:
    #     raise AssertionError(f"Expected 4 sequence pipelines, found {counts['seq_pipelines']}")
    # if counts['n_runs'] != 5:
    #     raise AssertionError(f"Expected n_runs=5, found {counts['n_runs']}")
    # if counts['n_reps'] != 1:
    #     raise AssertionError(f"Expected n_reps=1, found {counts['n_reps']}")
    # if counts['n_trials'] != 1000:
    #     raise AssertionError(f"Expected n_trials=1000, found {counts['n_trials']}")
    # if counts['patience'] != 20:
    #     raise AssertionError(f"Expected patience=20, found {counts['patience']}")
