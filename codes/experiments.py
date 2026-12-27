# ==================================================================
# experiments.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Core experimental routines, handling feature extraction, model training,
#            and hyperparameter optimization over multiple repetitions.
# ==================================================================

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import multiprocessing
import os
import shutil
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, product
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import configs, data_handler, optuna_db_helpers
else:
    import configs
    import data_handler
    import optuna_db_helpers


def require_dependency(module_name: str, package_name: str | None = None):
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        package = package_name or module_name
        raise RuntimeError(f'Missing dependency {package!r}. Install it from requirements.txt before running this stage.') from error


def make_scratch_dir(prefix: str) -> Path:
    configs.ensure_result_directories()
    path = configs.scratch_dir / f'{prefix}_{uuid.uuid4().hex}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def pipeline_label(extractor: str, model_name: str) -> str:
    extractor_upper = str(extractor).strip().upper()
    if extractor_upper in set(configs.seq_extractors):
        return f"{extractor_upper}_{str(model_name).replace('-', '').replace(' ', '_')}"
    return str(model_name)


def smart_code_from_pipeline(pipeline_name: str) -> str | None:
    head = pipeline_name.split('_', 1)[0]
    if len(head) != 3:
        return None
    return ''.join('L' if char == 'X' else char for char in head)


def family_from_pipeline(pipeline_name: str) -> str:
    if pipeline_name in configs.deep_baseline_order:
        return pipeline_name
    if '_' in pipeline_name:
        return pipeline_name.rsplit('_', 1)[-1]
    return pipeline_name


def compute_metrics(actual, predicted) -> dict[str, float]:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    absolute_error = np.abs(actual_array - predicted_array)
    mae = float(np.mean(absolute_error))
    mdae = float(np.median(absolute_error))
    denominator = np.abs(actual_array) + np.abs(predicted_array)
    nonzero = denominator != 0
    smape = float(np.mean(2.0 * absolute_error[nonzero] / denominator[nonzero]) * 100.0) if nonzero.any() else 0.0
    log_error = np.log1p(actual_array) - np.log1p(np.maximum(predicted_array, 0.0))
    variance = float(np.var(log_error))
    if len(log_error) <= 1:
        lsd = 0.0
    else:
        lsd = float(np.sqrt(np.sum((log_error - (-variance / 2.0)) ** 2) / (len(log_error) - 1)))
    return {'mae': mae, 'mdae': mdae, 'smape': smape, 'lsd': lsd}


def load_sparse_splits(path: Path):
    sparse = require_dependency('scipy.sparse', 'scipy').csr_matrix
    saved = np.load(path)
    train = sparse((saved['train_data'], saved['train_indices'], saved['train_indptr']), shape=tuple(saved['train_shape']), dtype=np.float32)
    val = sparse((saved['val_data'], saved['val_indices'], saved['val_indptr']), shape=tuple(saved['val_shape']), dtype=np.float32)
    test = sparse((saved['test_data'], saved['test_indices'], saved['test_indptr']), shape=tuple(saved['test_shape']), dtype=np.float32)
    return train, val, test


def maybe_dense(matrix, model_tag: str):
    if model_tag in {'ann', 'dnn', 'svr'}:
        return matrix.toarray().astype(np.float32)
    return matrix


def build_text_feature_cache(config: dict, train_texts: list[str], val_texts: list[str], test_texts: list[str], prefix: str) -> tuple[Path, dict[tuple, Path]]:
    scratch_dir = make_scratch_dir(prefix)
    feature_files = {}
    parameter_names = list(config.get('ext_params', {}).keys())
    combinations = list(product(*[config['ext_params'][name] for name in parameter_names])) if parameter_names else [()]
    for combination in combinations:
        extractor_kwargs = dict(config['extractor_kwargs'])
        for name, value in zip(parameter_names, combination):
            extractor_kwargs[name] = value
        train_x, val_x, test_x = extract_smartir(train_texts, val_texts, test_texts, **extractor_kwargs)
        key = tuple(sorted(extractor_kwargs.items()))
        digest = hashlib.md5(json.dumps(extractor_kwargs, sort_keys=True).encode(configs.default_encoding)).hexdigest()[:16]
        file_path = scratch_dir / f'{digest}.npz'
        np.savez_compressed(
            file_path,
            train_data=train_x.data,
            train_indices=train_x.indices,
            train_indptr=train_x.indptr,
            train_shape=np.asarray(train_x.shape),
            val_data=val_x.data,
            val_indices=val_x.indices,
            val_indptr=val_x.indptr,
            val_shape=np.asarray(val_x.shape),
            test_data=test_x.data,
            test_indices=test_x.indices,
            test_indptr=test_x.indptr,
            test_shape=np.asarray(test_x.shape),
        )
        feature_files[key] = file_path
        del train_x, val_x, test_x
        gc.collect()
    return scratch_dir, feature_files


def build_seq_feature_cache(extractor_tag: str, config: dict, train_texts: list[str], val_texts: list[str], test_texts: list[str], prefix: str) -> tuple[Path, dict[tuple, Path]]:
    scratch_dir = make_scratch_dir(prefix)
    feature_files = {}
    parameter_names = list(config.get('ext_params', {}).keys())
    combinations = list(product(*[config['ext_params'][name] for name in parameter_names])) if parameter_names else [()]
    for combination in combinations:
        extractor_kwargs = dict(config['extractor_kwargs'])
        for name, value in zip(parameter_names, combination):
            extractor_kwargs[name] = value
        (train_x, train_lengths), (val_x, val_lengths), (test_x, test_lengths) = build_sequences(
            extractor_tag,
            train_texts,
            val_texts,
            test_texts,
            extractor_kwargs,
        )
        key = tuple(sorted(extractor_kwargs.items()))
        digest = hashlib.md5(json.dumps(extractor_kwargs, sort_keys=True).encode(configs.default_encoding)).hexdigest()[:16]
        file_path = scratch_dir / f'{digest}.npz'
        np.savez_compressed(
            file_path,
            train_x=train_x,
            train_lengths=train_lengths,
            val_x=val_x,
            val_lengths=val_lengths,
            test_x=test_x,
            test_lengths=test_lengths,
        )
        feature_files[key] = file_path
        del train_x, train_lengths, val_x, val_lengths, test_x, test_lengths
        gc.collect()
        clear_torch_memory()
    return scratch_dir, feature_files


def extract_smartir(train_texts: list[str], val_texts: list[str], test_texts: list[str], smartirs: str, keep_n: int, no_below: int, no_above: float, slope: float):
    Dictionary = require_dependency('gensim.corpora', 'gensim').Dictionary
    TfidfModel = require_dependency('gensim.models', 'gensim').TfidfModel
    sparse = require_dependency('scipy.sparse', 'scipy').csr_matrix
    train_tokens = [str(text).lower().split() for text in train_texts]
    val_tokens = [str(text).lower().split() for text in val_texts]
    test_tokens = [str(text).lower().split() for text in test_texts]
    dictionary = Dictionary(train_tokens)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above, keep_n=keep_n)
    dictionary.compactify()
    vocab_size = len(dictionary)
    train_bow = [dictionary.doc2bow(tokens) for tokens in train_tokens]
    val_bow = [dictionary.doc2bow(tokens) for tokens in val_tokens]
    test_bow = [dictionary.doc2bow(tokens) for tokens in test_tokens]
    pivot = (sum(len(document) for document in train_bow) / max(len(train_bow), 1)) if train_bow else 1.0
    tfidf = TfidfModel(train_bow, smartirs=smartirs, pivot=pivot, slope=slope)
    if len(smartirs) >= 3 and smartirs[2] in {'u', 'b'}:
        fallback = {term_id: len(token) for term_id, token in dictionary.items()}
        if getattr(tfidf, 'term_lens', None) is None:
            tfidf.term_lens = getattr(tfidf, 'term_lengths', None) or fallback
        if getattr(tfidf, 'term_lengths', None) is None:
            tfidf.term_lengths = tfidf.term_lens

    def transform(corpus):
        rows, cols, values = [], [], []
        for row_index, document in enumerate(corpus):
            if not document:
                continue
            try:
                transformed = tfidf[document]
                transformed = transformed if isinstance(transformed, list) else list(transformed)
            except (ValueError, ZeroDivisionError):
                transformed = []
            except AttributeError:
                if getattr(tfidf, 'term_lens', None) is None and getattr(tfidf, 'term_lengths', None) is not None:
                    tfidf.term_lens = tfidf.term_lengths
                if getattr(tfidf, 'term_lengths', None) is None and getattr(tfidf, 'term_lens', None) is not None:
                    tfidf.term_lengths = tfidf.term_lens
                try:
                    transformed = tfidf[document]
                    transformed = transformed if isinstance(transformed, list) else list(transformed)
                except (ValueError, ZeroDivisionError):
                    transformed = []
            for column_index, weight in transformed:
                if 0 <= column_index < vocab_size:
                    rows.append(row_index)
                    cols.append(column_index)
                    values.append(weight)
        return sparse(
            (
                np.asarray(values, dtype=np.float32),
                (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(len(corpus), vocab_size),
            dtype=np.float32,
        )

    return transform(train_bow), transform(val_bow), transform(test_bow)


def extract_word2vec_sequences(train_texts: list[str], val_texts: list[str], test_texts: list[str], max_len: int, dim: int, epochs: int, min_count: int, window: int):
    Word2Vec = require_dependency('gensim.models', 'gensim').Word2Vec
    tokenized_train = [str(text).lower().split() for text in train_texts]
    word2vec = Word2Vec(
        sentences=tokenized_train,
        vector_size=dim,
        window=window,
        min_count=min_count,
        workers=1,
        epochs=epochs,
        seed=configs.model_random_state,
    )

    def build_split(texts: list[str]):
        vectors = np.zeros((len(texts), max_len, dim), dtype=np.float32)
        lengths = np.zeros(len(texts), dtype=np.int32)
        for row_index, text in enumerate(texts):
            tokens = str(text).lower().split()[:max_len]
            lengths[row_index] = max(len(tokens), 1)
            for col_index, token in enumerate(tokens):
                if token in word2vec.wv:
                    vectors[row_index, col_index] = word2vec.wv[token]
        return vectors, lengths

    return build_split(train_texts), build_split(val_texts), build_split(test_texts)


def extract_roberta_sequences(train_texts: list[str], val_texts: list[str], test_texts: list[str], model_name: str, max_length: int, batch_size: int):
    torch = require_dependency('torch')
    transformers = require_dependency('transformers', 'transformers')
    transformers.logging.set_verbosity_error()
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, token=configs.hf_token or None)
    model = transformers.AutoModel.from_pretrained(model_name, token=configs.hf_token or None)
    device_name = configs.roberta_device
    if device_name == 'auto':
        device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_name)
    model = model.to(device)
    model.eval()

    def encode_split(texts: list[str]):
        all_hidden = []
        all_lengths = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_text = [str(text) for text in texts[start:start + batch_size]]
                encoded = tokenizer(
                    batch_text,
                    padding='max_length',
                    truncation=True,
                    max_length=max_length,
                    return_tensors='pt',
                ).to(device)
                outputs = model(**encoded)
                all_hidden.append(outputs.last_hidden_state.detach().cpu().to(torch.float16).numpy())
                all_lengths.append(encoded['attention_mask'].sum(dim=1).detach().cpu().numpy().astype(np.int32))
                del outputs, encoded
        return np.concatenate(all_hidden).astype(np.float32), np.concatenate(all_lengths)

    train_hidden, train_lengths = encode_split(train_texts)
    val_hidden, val_lengths = encode_split(val_texts)
    test_hidden, test_lengths = encode_split(test_texts)
    del model, tokenizer
    clear_torch_memory()
    return (train_hidden, train_lengths), (val_hidden, val_lengths), (test_hidden, test_lengths)


def build_sequences(extractor_tag: str, train_texts: list[str], val_texts: list[str], test_texts: list[str], extractor_kwargs: dict):
    if extractor_tag == 'WORD2VEC':
        kwargs = dict(extractor_kwargs)
        kwargs.setdefault('max_len', configs.word2vec_max_len[-1])
        kwargs.setdefault('dim', configs.word2vec_dim[1])
        kwargs.setdefault('epochs', configs.word2vec_epochs[0])
        kwargs.setdefault('min_count', configs.word2vec_min_count)
        kwargs.setdefault('window', configs.word2vec_window)
        return extract_word2vec_sequences(train_texts, val_texts, test_texts, **kwargs)
    if extractor_tag == 'ROBERTA':
        kwargs = dict(extractor_kwargs)
        kwargs.setdefault('model_name', configs.roberta_model_name[0])
        kwargs.setdefault('max_length', configs.roberta_max_length[1])
        kwargs.setdefault('batch_size', configs.roberta_batch_size[0])
        return extract_roberta_sequences(train_texts, val_texts, test_texts, **kwargs)
    raise ValueError(f'Unknown sequence extractor: {extractor_tag}')


def clear_torch_memory() -> None:
    try:
        torch = importlib.import_module('torch')
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()


def build_sequence_model(model_tag: str, input_size: int, params: dict):
    torch = require_dependency('torch')
    nn = require_dependency('torch.nn', 'torch.nn')

    class HighwayLayer(nn.Module):
        def __init__(self, hidden_size: int):
            super().__init__()
            self.transform = nn.Linear(hidden_size, hidden_size)
            self.gate = nn.Linear(hidden_size, hidden_size)
            nn.init.constant_(self.gate.bias, -1.0)

        def forward(self, tensor):
            hidden = torch.relu(self.transform(tensor))
            gate = torch.sigmoid(self.gate(tensor))
            return gate * hidden + (1.0 - gate) * tensor

    class Ldrnn(nn.Module):
        def __init__(self):
            super().__init__()
            hidden_size = int(params['hidden_size'])
            proj_size = hidden_size // 2 or hidden_size
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
            self.lstm_dropout = nn.Dropout(float(params['lstm_dropout']))
            self.projection = nn.Linear(hidden_size, proj_size)
            self.pre_dropout = nn.Dropout(float(params['rhn_dropout']))
            self.highway = HighwayLayer(proj_size)
            self.depth = int(params['rhn_depth'])
            self.post_dropout = nn.Dropout(float(params['rhn_dropout']))
            self.regressor = nn.Linear(proj_size, 1)

        def forward(self, features, lengths):
            output, _ = self.lstm(features)
            output = self.lstm_dropout(output)
            device_lengths = lengths.to(output.device)
            mask = (torch.arange(output.size(1), device=output.device).unsqueeze(0) < device_lengths.unsqueeze(1)).unsqueeze(-1)
            pooled = (output * mask).sum(1) / device_lengths.float().unsqueeze(1).clamp(min=1.0)
            pooled = torch.relu(self.projection(pooled))
            pooled = self.pre_dropout(pooled)
            for _ in range(self.depth):
                pooled = self.highway(pooled)
            pooled = self.post_dropout(pooled)
            return self.regressor(pooled).squeeze(-1)

    class Bilstm(nn.Module):
        def __init__(self):
            super().__init__()
            hidden_size = int(params['hidden_size'])
            num_layers = int(params['num_layers'])
            dropout = float(params['dropout'])
            self.bilstm = nn.LSTM(
                input_size,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.dropout = nn.Dropout(dropout)
            self.regressor = nn.Linear(hidden_size * 2, 1)

        def forward(self, features, lengths):
            lengths_cpu = lengths.cpu().clamp(min=1, max=features.size(1))
            packed = nn.utils.rnn.pack_padded_sequence(features, lengths_cpu, batch_first=True, enforce_sorted=False)
            packed_output, _ = self.bilstm(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=features.size(1))
            output = self.dropout(output)
            device_lengths = lengths_cpu.to(output.device)
            mask = (torch.arange(output.size(1), device=output.device).unsqueeze(0) < device_lengths.unsqueeze(1)).unsqueeze(-1)
            pooled = (output * mask).sum(1) / device_lengths.float().unsqueeze(1).clamp(min=1.0)
            return self.regressor(pooled).squeeze(-1)

    if model_tag == 'ldrnn':
        return Ldrnn()
    if model_tag == 'bilstm':
        return Bilstm()
    raise ValueError(f'Unknown sequence model: {model_tag}')


def make_sequence_loader(features, lengths, targets, batch_size: int, shuffle: bool):
    torch = require_dependency('torch')
    TensorDataset = require_dependency('torch.utils.data', 'torch.utils.data').TensorDataset
    DataLoader = require_dependency('torch.utils.data', 'torch.utils.data').DataLoader
    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(targets, dtype=torch.float32),
    )
    pin_memory = torch.cuda.is_available() and getattr(features, 'nbytes', 0) < 200 * 1024 * 1024
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=shuffle, num_workers=0, pin_memory=pin_memory)


def resolve_device():
    torch = require_dependency('torch')
    if configs.roberta_device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(configs.roberta_device)


def train_sequence_model(model, train_x, train_lengths, train_y, val_x, val_lengths, val_y, params: dict, trial=None) -> tuple[float, int]:
    torch = require_dependency('torch')
    nn = require_dependency('torch.nn', 'torch.nn')
    device = resolve_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params['lr']))
    criterion = nn.L1Loss()
    train_loader = make_sequence_loader(train_x, train_lengths, train_y, int(params['batch_size']), True)
    val_loader = make_sequence_loader(val_x, val_lengths, val_y, int(params['batch_size']), False)
    best_mae = float('inf')
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(configs.seq_max_epochs):
        model.train()
        for batch_x, batch_lengths, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_lengths = batch_lengths.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            predictions = model(batch_x, batch_lengths)
            loss = criterion(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), configs.clip_grad_norm)
            optimizer.step()
        model.eval()
        predictions = []
        actual = []
        with torch.no_grad():
            for batch_x, batch_lengths, batch_y in val_loader:
                batch_predictions = model(batch_x.to(device), batch_lengths.to(device)).detach().cpu().numpy()
                predictions.extend(batch_predictions)
                actual.extend(batch_y.numpy())
        val_mae = float(np.mean(np.abs(np.asarray(predictions) - np.asarray(actual))))
        if trial is not None:
            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise require_dependency('optuna').TrialPruned()
        if val_mae < best_mae - 1e-6:
            best_mae = val_mae
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            epochs_without_improvement = 0
            best_epoch = epoch
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= configs.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_mae, best_epoch


def train_sequence_model_fixed_epochs(model, train_x, train_lengths, train_y, n_epochs: int, params: dict) -> None:
    torch = require_dependency('torch')
    nn = require_dependency('torch.nn', 'torch.nn')
    device = resolve_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params['lr']))
    criterion = nn.L1Loss()
    loader = make_sequence_loader(train_x, train_lengths, train_y, int(params['batch_size']), True)
    for _ in range(n_epochs):
        model.train()
        for batch_x, batch_lengths, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_lengths = batch_lengths.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            predictions = model(batch_x, batch_lengths)
            loss = criterion(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), configs.clip_grad_norm)
            optimizer.step()


def predict_sequence_model(model, features, lengths, batch_size: int):
    torch = require_dependency('torch')
    device = resolve_device()
    loader = make_sequence_loader(features, lengths, np.zeros(len(features), dtype=np.float32), batch_size, False)
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch_x, batch_lengths, _ in loader:
            batch_predictions = model(batch_x.to(device), batch_lengths.to(device)).detach().cpu().numpy()
            predictions.extend(batch_predictions)
    return np.asarray(predictions, dtype=np.float32)


def build_trial_model_params(trial, config: dict) -> dict:
    return {name: trial.suggest_categorical(name, values) for name, values in config['params'].items()}


def build_text_model_params(trial, config: dict) -> dict:
    return {name: trial.suggest_categorical(name, values) for name, values in config['params'].items()}


def text_validation_prediction(model_tag: str, params: dict, train_x, train_y, val_x, val_y, nthread: int):
    if model_tag == 'xgb':
        xgb = require_dependency('xgboost', 'xgboost')
        search = dict(params)
        search.update(
            {
                'verbosity': 0,
                'nthread': nthread,
                'objective': configs.xgb_objective,
                'eval_metric': configs.xgb_eval_metric,
                'tree_method': configs.xgb_tree_method,
                'random_state': configs.model_random_state,
            }
        )
        model = xgb.XGBRegressor(**search, early_stopping_rounds=configs.xgb_early_stopping_rounds)
        model.fit(train_x, train_y, eval_set=[(val_x, val_y)], verbose=False)
        return np.asarray(model.predict(val_x), dtype=np.float32)
    if model_tag == 'rf':
        RandomForestRegressor = require_dependency('sklearn.ensemble', 'scikit-learn').RandomForestRegressor
        model = RandomForestRegressor(**params, random_state=configs.model_random_state, n_jobs=nthread)
        model.fit(train_x, train_y)
        return np.asarray(model.predict(val_x), dtype=np.float32)
    if model_tag == 'ann':
        MLPRegressor = require_dependency('sklearn.neural_network', 'scikit-learn').MLPRegressor
        search = dict(params)
        hidden_size = search.pop('hidden_size')
        search['hidden_layer_sizes'] = (hidden_size,)
        search.setdefault('solver', configs.mlp_solver)
        search.setdefault('max_iter', configs.mlp_max_iter)
        search.setdefault('random_state', configs.model_random_state)
        model = MLPRegressor(**search)
        model.fit(train_x, train_y)
        return np.asarray(model.predict(val_x), dtype=np.float32)
    if model_tag == 'dnn':
        MLPRegressor = require_dependency('sklearn.neural_network', 'scikit-learn').MLPRegressor
        search = dict(params)
        hidden_size = search.pop('hidden_size')
        depth = search.pop('depth')
        search['hidden_layer_sizes'] = tuple([hidden_size] * depth)
        search.setdefault('solver', configs.mlp_solver)
        search.setdefault('max_iter', configs.mlp_max_iter)
        search.setdefault('random_state', configs.model_random_state)
        model = MLPRegressor(**search)
        model.fit(train_x, train_y)
        return np.asarray(model.predict(val_x), dtype=np.float32)
    SVR = require_dependency('sklearn.svm', 'scikit-learn').SVR
    model = SVR(**params)
    model.fit(train_x, train_y)
    return np.asarray(model.predict(val_x), dtype=np.float32)


def text_final_prediction(model_tag: str, params: dict, train_x, train_y, test_x, nthread: int):
    if model_tag == 'xgb':
        xgb = require_dependency('xgboost', 'xgboost')
        search = dict(params)
        search.update(
            {
                'verbosity': 0,
                'nthread': nthread,
                'objective': configs.xgb_objective,
                'eval_metric': configs.xgb_eval_metric,
                'tree_method': configs.xgb_tree_method,
                'random_state': configs.model_random_state,
            }
        )
        model = xgb.XGBRegressor(**search)
        model.fit(train_x, train_y, verbose=False)
        return np.asarray(model.predict(test_x), dtype=np.float32)
    if model_tag == 'rf':
        RandomForestRegressor = require_dependency('sklearn.ensemble', 'scikit-learn').RandomForestRegressor
        model = RandomForestRegressor(**params, random_state=configs.model_random_state, n_jobs=nthread)
        model.fit(train_x, train_y)
        return np.asarray(model.predict(test_x), dtype=np.float32)
    if model_tag == 'ann':
        MLPRegressor = require_dependency('sklearn.neural_network', 'scikit-learn').MLPRegressor
        search = dict(params)
        hidden_size = search.pop('hidden_size')
        search['hidden_layer_sizes'] = (hidden_size,)
        search.setdefault('solver', configs.mlp_solver)
        search.setdefault('max_iter', configs.mlp_max_iter)
        search.setdefault('random_state', configs.model_random_state)
        model = MLPRegressor(**search)
        model.fit(train_x, train_y)
        return np.asarray(model.predict(test_x), dtype=np.float32)
    if model_tag == 'dnn':
        MLPRegressor = require_dependency('sklearn.neural_network', 'scikit-learn').MLPRegressor
        search = dict(params)
        hidden_size = search.pop('hidden_size')
        depth = search.pop('depth')
        search['hidden_layer_sizes'] = tuple([hidden_size] * depth)
        search.setdefault('solver', configs.mlp_solver)
        search.setdefault('max_iter', configs.mlp_max_iter)
        search.setdefault('random_state', configs.model_random_state)
        model = MLPRegressor(**search)
        model.fit(train_x, train_y)
        return np.asarray(model.predict(test_x), dtype=np.float32)
    SVR = require_dependency('sklearn.svm', 'scikit-learn').SVR
    model = SVR(**params)
    model.fit(train_x, train_y)
    return np.asarray(model.predict(test_x), dtype=np.float32)


def set_worker_threads(thread_count: int):
    os.environ['OMP_NUM_THREADS'] = str(thread_count)
    os.environ['OPENBLAS_NUM_THREADS'] = str(thread_count)
    os.environ['MKL_NUM_THREADS'] = str(thread_count)
    os.environ['ARROW_IO_THREADS'] = '1'
    try:
        require_dependency('threadpoolctl').threadpool_limits(limits=thread_count)
    except RuntimeError:
        return


def text_hpo_worker(study_name: str, feature_files: dict, config: dict, train_y, val_y, n_trials: int, timeout: int, nthread: int):
    optuna = require_dependency('optuna')
    set_worker_threads(nthread)
    study = optuna.load_study(study_name=study_name, storage=optuna_db_helpers.storage_url())
    cache = {}

    def objective(trial):
        extractor_kwargs = dict(config['extractor_kwargs'])
        for name, values in config.get('ext_params', {}).items():
            extractor_kwargs[name] = trial.suggest_categorical(f'ext_{name}', values)
        key = tuple(sorted(extractor_kwargs.items()))
        if key not in cache:
            cache[key] = load_sparse_splits(feature_files[key])
        train_matrix, val_matrix, _ = cache[key]
        train_features = maybe_dense(train_matrix, config['model_tag'])
        val_features = maybe_dense(val_matrix, config['model_tag'])
        params = build_text_model_params(trial, config)
        predicted = text_validation_prediction(config['model_tag'], params, train_features, train_y, val_features, val_y, nthread)
        return float(np.mean(np.abs(predicted - val_y)))

    study.optimize(objective, n_trials=n_trials, n_jobs=1, timeout=timeout, callbacks=[optuna_db_helpers.patience_callback(configs.patience)])


def prepare_text_result_df(dataset_name: str, run_number: int, pipeline_name: str, extractor: str, model_name: str, ids: list[int], actual, predicted, best_val_mae: float, best_params: dict, elapsed: float) -> pd.DataFrame:
    metrics = compute_metrics(actual, predicted)
    df = pd.DataFrame({'id': ids, 'actual': actual, 'predicted': predicted})
    df['dataset'] = dataset_name
    df['run'] = run_number
    df['rep'] = 1
    df['pipeline'] = pipeline_name
    df['extractor'] = extractor
    df['model'] = model_name
    df['family'] = family_from_pipeline(pipeline_name)
    df['smart_code'] = smart_code_from_pipeline(pipeline_name)
    for metric_name, value in metrics.items():
        df[metric_name] = value
    df['best_val_mae'] = float(best_val_mae)
    df['elapsed_sec'] = float(elapsed)
    df['best_params'] = json.dumps(best_params, sort_keys=True, default=str)
    return df


def run_text_pipeline(dataset_name: str, run_number: int, pipeline_name: str, config: dict, train_texts: list[str], val_texts: list[str], test_texts: list[str], train_y, val_y, test_y, test_ids: list[int], results_dir: Path, feature_files: dict | None = None):
    output_dir = results_dir / dataset_name / f'run{run_number:02d}'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{dataset_name}_run{run_number:02d}__{pipeline_name}.parquet'
    if output_path.exists():
        return pd.read_parquet(output_path)
    own_cache = False
    cache_dir = None
    if feature_files is None:
        cache_dir, feature_files = build_text_feature_cache(config, train_texts, val_texts, test_texts, f'text_{dataset_name}_{run_number:02d}_{pipeline_name}')
        own_cache = True
    start = time.time()
    ext_param_names = list(config.get('ext_params', {}).keys())
    ext_combinations = list(product(*[config['ext_params'][name] for name in ext_param_names])) if ext_param_names else [()]
    best_trial = None
    if configs.use_shared_storage() and configs.n_workers > 1:
        study_name = f'{dataset_name}_run{run_number:02d}__{pipeline_name}'
        if configs.storage_backend == 'postgres':
            optuna_db_helpers.fast_delete_study(study_name)
        else:
            optuna_db_helpers.delete_study(study_name)
        study = optuna_db_helpers.create_study(study_name, shared=True, load_if_exists=False)
        for combination in ext_combinations:
            enqueued = {f'ext_{name}': value for name, value in zip(ext_param_names, combination)}
            if enqueued:
                study.enqueue_trial(enqueued)
        optuna_db_helpers.create_indexes()
        optuna_db_helpers.dispose_study(study)
        cpu_total = max(1, os.cpu_count() or 1)
        worker_count = max(1, min(configs.n_workers, cpu_total if config['model_tag'] == 'svr' else max(1, cpu_total // 2)))
        thread_count = 1 if config['model_tag'] == 'svr' else max(1, cpu_total // max(1, worker_count))
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=set_worker_threads,
            initargs=(thread_count,),
        ) as executor:
            per_worker = configs.n_trials // worker_count
            remainder = configs.n_trials % worker_count
            trial_allocations = [per_worker + (1 if i < remainder else 0) for i in range(worker_count)]
            futures = [
                executor.submit(
                    text_hpo_worker,
                    study_name,
                    feature_files,
                    config,
                    train_y,
                    val_y,
                    trial_allocations[i],
                    configs.hpo_timeout,
                    thread_count,
                )
                for i in range(worker_count)
            ]
            for future in futures:
                future.result()
        optuna = require_dependency('optuna')
        study = optuna.load_study(study_name=study_name, storage=optuna_db_helpers.storage_url())
        best_trial = study.best_trial
        optuna_db_helpers.dispose_study(study)
    else:
        optuna = require_dependency('optuna')
        study = optuna_db_helpers.create_study(f'{dataset_name}_run{run_number:02d}__{pipeline_name}', shared=False, load_if_exists=False)
        for combination in ext_combinations:
            enqueued = {f'ext_{name}': value for name, value in zip(ext_param_names, combination)}
            if enqueued:
                study.enqueue_trial(enqueued)
        cache = {}

        def objective(trial):
            extractor_kwargs = dict(config['extractor_kwargs'])
            for name, values in config.get('ext_params', {}).items():
                extractor_kwargs[name] = trial.suggest_categorical(f'ext_{name}', values)
            key = tuple(sorted(extractor_kwargs.items()))
            if key not in cache:
                cache[key] = load_sparse_splits(feature_files[key])
            train_matrix, val_matrix, _ = cache[key]
            params = build_text_model_params(trial, config)
            predicted = text_validation_prediction(
                config['model_tag'],
                params,
                maybe_dense(train_matrix, config['model_tag']),
                train_y,
                maybe_dense(val_matrix, config['model_tag']),
                val_y,
                max(1, os.cpu_count() or 1),
            )
            return float(np.mean(np.abs(predicted - val_y)))

        study.optimize(objective, n_trials=configs.n_trials, n_jobs=1, timeout=configs.hpo_timeout, callbacks=[optuna_db_helpers.patience_callback(configs.patience)])
        best_trial = study.best_trial
    best_extractor_kwargs = dict(config['extractor_kwargs'])
    for name in config.get('ext_params', {}):
        key = f'ext_{name}'
        if key in best_trial.params:
            best_extractor_kwargs[name] = best_trial.params[key]
    best_model_params = {key: value for key, value in best_trial.params.items() if not key.startswith('ext_')}
    train_matrix, val_matrix, test_matrix = load_sparse_splits(feature_files[tuple(sorted(best_extractor_kwargs.items()))])
    if config['model_tag'] in {'ann', 'dnn', 'svr'}:
        train_features = train_matrix.toarray().astype(np.float32)
        val_features = val_matrix.toarray().astype(np.float32)
        test_features = test_matrix.toarray().astype(np.float32)
        trainval_features = np.vstack([train_features, val_features])
    else:
        sparse = require_dependency('scipy.sparse', 'scipy')
        train_features = train_matrix
        val_features = val_matrix
        test_features = test_matrix
        trainval_features = sparse.vstack([train_matrix, val_matrix], format='csr')
    trainval_y = np.concatenate([train_y, val_y]).astype(np.float32)
    predicted = np.maximum(text_final_prediction(config['model_tag'], best_model_params, trainval_features, trainval_y, test_features, max(1, (os.cpu_count() or 2) - 1)), 0.0)
    df = prepare_text_result_df(
        dataset_name,
        run_number,
        pipeline_name,
        config['extractor'],
        pipeline_name.rsplit('_', 1)[-1],
        test_ids,
        np.asarray(test_y, dtype=np.float32),
        predicted,
        float(best_trial.value),
        {'extractor': best_extractor_kwargs, 'model': best_model_params},
        time.time() - start,
    )
    df.to_parquet(output_path, index=False)
    if own_cache and cache_dir is not None:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return df


def run_sequence_pipeline(dataset_name: str, run_number: int, extractor_tag: str, model_name: str, config: dict, train_texts: list[str] | None, val_texts: list[str] | None, test_texts: list[str] | None, train_y, val_y, test_y, test_ids: list[int], results_dir: Path, feature_files: dict | None = None):
    safe_model = model_name.replace('-', '').replace(' ', '_')
    pipeline_name = f'{extractor_tag}_{safe_model}'
    output_dir = results_dir / dataset_name / f'run{run_number:02d}'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{dataset_name}_run{run_number:02d}__{pipeline_name}.parquet'
    if output_path.exists():
        return pd.read_parquet(output_path)
    own_cache = False
    cache_dir = None
    if feature_files is None:
        if train_texts is None or val_texts is None or test_texts is None:
            raise ValueError('Sequence extraction requires train_texts, val_texts, and test_texts when feature_files is not provided.')
        cache_dir, feature_files = build_seq_feature_cache(extractor_tag, config, train_texts, val_texts, test_texts, f'seq_{dataset_name}_{run_number:02d}_{pipeline_name}')
        own_cache = True
    start = time.time()
    ext_param_names = list(config.get('ext_params', {}).keys())
    ext_combinations = list(product(*[config['ext_params'][name] for name in ext_param_names])) if ext_param_names else [()]
    study_name = f'{dataset_name}_run{run_number:02d}__{pipeline_name}'
    shared = configs.use_shared_storage()
    if shared:
        if configs.storage_backend == 'postgres':
            optuna_db_helpers.fast_delete_study(study_name)
        else:
            optuna_db_helpers.delete_study(study_name)
    study = optuna_db_helpers.create_study(study_name, shared=shared, load_if_exists=False)
    for combination in ext_combinations:
        enqueued = {f'ext_{name}': value for name, value in zip(ext_param_names, combination)}
        if enqueued:
            study.enqueue_trial(enqueued)
    cache = {}

    def objective(trial):
        extractor_kwargs = dict(config['extractor_kwargs'])
        for name, values in config.get('ext_params', {}).items():
            extractor_kwargs[name] = trial.suggest_categorical(f'ext_{name}', values)
        key = tuple(sorted(extractor_kwargs.items()))
        if key not in cache:
            saved = np.load(feature_files[key])
            cache[key] = (
                saved['train_x'].copy(),
                saved['train_lengths'].copy(),
                saved['val_x'].copy(),
                saved['val_lengths'].copy(),
            )
        train_x, train_lengths, val_x, val_lengths = cache[key]
        params = build_trial_model_params(trial, config)
        model = build_sequence_model(config['model_tag'], train_x.shape[-1], params)
        try:
            score, best_epoch = train_sequence_model(model, train_x, train_lengths, train_y, val_x, val_lengths, val_y, params, trial=trial)
            trial.set_user_attr('best_epoch', best_epoch)
        finally:
            del model
            clear_torch_memory()
        return float(score)

    study.optimize(objective, n_trials=configs.n_trials, n_jobs=1, timeout=configs.hpo_timeout, callbacks=[optuna_db_helpers.patience_callback(configs.patience)])
    best_trial = study.best_trial
    if shared:
        optuna_db_helpers.dispose_study(study)
    best_extractor_kwargs = dict(config['extractor_kwargs'])
    for name in config.get('ext_params', {}):
        key = f'ext_{name}'
        if key in best_trial.params:
            best_extractor_kwargs[name] = best_trial.params[key]
    best_model_params = {key: value for key, value in best_trial.params.items() if not key.startswith('ext_')}
    saved = np.load(feature_files[tuple(sorted(best_extractor_kwargs.items()))])
    train_x = saved['train_x']
    train_lengths = saved['train_lengths']
    val_x = saved['val_x']
    val_lengths = saved['val_lengths']
    test_x = saved['test_x']
    test_lengths = saved['test_lengths']
    trainval_x = np.concatenate([train_x, val_x], axis=0)
    trainval_lengths = np.concatenate([train_lengths, val_lengths], axis=0)
    trainval_y = np.concatenate([train_y, val_y], axis=0).astype(np.float32)
    best_epoch_count = best_trial.user_attrs.get('best_epoch', 0)
    final_model = build_sequence_model(config['model_tag'], trainval_x.shape[-1], best_model_params)
    train_sequence_model_fixed_epochs(final_model, trainval_x, trainval_lengths, trainval_y, best_epoch_count + 1, best_model_params)
    predicted = np.maximum(predict_sequence_model(final_model, test_x, test_lengths, int(best_model_params['batch_size'])), 0.0)
    del final_model
    clear_torch_memory()
    df = prepare_text_result_df(
        dataset_name,
        run_number,
        pipeline_name,
        extractor_tag,
        model_name,
        test_ids,
        np.asarray(test_y, dtype=np.float32),
        predicted,
        float(best_trial.value),
        {'extractor': best_extractor_kwargs, 'model': best_model_params},
        time.time() - start,
    )
    df.to_parquet(output_path, index=False)
    if own_cache and cache_dir is not None:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return df


def list_result_dfs(results_dir: Path) -> list[pd.DataFrame]:
    dfs = []
    if not results_dir.exists():
        return dfs
    for path in sorted(results_dir.glob('**/*.parquet')):
        if path.name.startswith('__'):
            continue
        dfs.append(pd.read_parquet(path))
    return dfs


def result_path(dataset_name: str, run_number: int, pipeline_name: str, results_dir: Path | None = None) -> Path:
    results_dir = Path(results_dir or configs.estimation_dir)
    return results_dir / dataset_name / f'run{run_number:02d}' / f'{dataset_name}_run{run_number:02d}__{pipeline_name}.parquet'


def sequence_pipeline_name(extractor_tag: str, model_name: str) -> str:
    safe_model = model_name.replace('-', '').replace(' ', '_')
    return f'{extractor_tag}_{safe_model}'


def run_experiments(text_only: bool = False, seq_only: bool = False):
    configs.ensure_result_directories()
    dataset_names = data_handler.list_dataset_names(configs.prepared_dir)
    if not dataset_names:
        raise RuntimeError(f'No prepared datasets found under {configs.prepared_dir}. Run the data stage first.')
    text_pipelines = [] if seq_only else configs.text_pipeline_names()
    seq_pipelines = [] if text_only else list(configs.seq_pipelines)
    for dataset_name in dataset_names:
        for run_number in range(1, configs.n_runs + 1):
            missing_text_pipelines = [
                pipeline_name
                for pipeline_name in text_pipelines
                if not result_path(dataset_name, run_number, pipeline_name).exists()
            ]
            missing_seq_pipelines = [
                pipeline
                for pipeline in seq_pipelines
                if not result_path(dataset_name, run_number, sequence_pipeline_name(*pipeline)).exists()
            ]
            if not missing_text_pipelines and not missing_seq_pipelines:
                continue
            train_df, val_df, test_df = data_handler.read_run(dataset_name, run_number, configs.prepared_dir)
            train_texts = train_df['text_processed'].tolist()
            val_texts = val_df['text_processed'].tolist()
            test_texts = test_df['text_processed'].tolist()
            train_y = train_df['storypoint'].to_numpy(dtype=np.float32)
            val_y = val_df['storypoint'].to_numpy(dtype=np.float32)
            test_y = test_df['storypoint'].to_numpy(dtype=np.float32)
            test_ids = test_df['source_index'].astype(int).tolist()
            text_configs = configs.text_pipeline_configs(len(train_df)) if missing_text_pipelines else {}
            for smart_key, grouped_pipelines in groupby(sorted(missing_text_pipelines, key=lambda item: item[:3]), key=lambda item: item[:3]):
                grouped = list(grouped_pipelines)
                seed_pipeline = grouped[0]
                cache_dir, feature_files = build_text_feature_cache(text_configs[seed_pipeline], train_texts, val_texts, test_texts, f'{dataset_name}_{run_number:02d}_{smart_key}')
                try:
                    for pipeline_name in grouped:
                        run_text_pipeline(
                            dataset_name,
                            run_number,
                            pipeline_name,
                            text_configs[pipeline_name],
                            train_texts,
                            val_texts,
                            test_texts,
                            train_y,
                            val_y,
                            test_y,
                            test_ids,
                            configs.estimation_dir,
                            feature_files=feature_files,
                        )
                finally:
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    gc.collect()
            for extractor_tag, grouped_pipelines in groupby(sorted(missing_seq_pipelines, key=lambda item: item[0]), key=lambda item: item[0]):
                grouped = list(grouped_pipelines)
                seq_configs = configs.seq_pipeline_configs(len(train_df), extractor_tag)
                cache_dir, feature_files = build_seq_feature_cache(extractor_tag, seq_configs[grouped[0][1]], train_texts, val_texts, test_texts, f'{dataset_name}_{run_number:02d}_{extractor_tag}')
                try:
                    for _, model_name in grouped:
                        run_sequence_pipeline(
                            dataset_name,
                            run_number,
                            extractor_tag,
                            model_name,
                            seq_configs[model_name],
                            train_texts,
                            val_texts,
                            test_texts,
                            train_y,
                            val_y,
                            test_y,
                            test_ids,
                            configs.estimation_dir,
                            feature_files=feature_files,
                        )
                finally:
                    shutil.rmtree(cache_dir, ignore_errors=True)
                    gc.collect()
                    clear_torch_memory()
    summary_path = configs.estimation_dir / '__summary_all.parquet'
    all_individual_dfs = list_result_dfs(configs.estimation_dir)
    if all_individual_dfs:
        summary = pd.concat(all_individual_dfs, ignore_index=True)
        row_key = [col for col in ['dataset', 'run', 'rep', 'pipeline', 'id'] if col in summary.columns]
        if row_key:
            summary = summary.drop_duplicates(subset=row_key, keep='last').reset_index(drop=True)
        summary.to_parquet(summary_path, index=False)
    else:
        summary = pd.DataFrame()
    return {'results_dir': str(configs.estimation_dir), 'summary_file': str(summary_path), 'rows': int(len(summary))}
