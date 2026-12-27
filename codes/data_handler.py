# ==================================================================
# data_handler.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Dataset loading, text cleaning, preprocessing, and 
#            data partitioning (train/test splits) operations.
# ==================================================================

# StoryPoint-SMART data preparation and split handling.
from __future__ import annotations

import glob
import re
from pathlib import Path

import pandas as pd

if __package__:
    from . import configs
else:
    import configs

def clean_text(text: object) -> str:
    cleaned = str(text)
    cleaned = re.sub(r'http\S+|www\S+', ' ', cleaned)
    cleaned = re.sub(r'```.*?```', ' ', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'`[^`]*`', ' ', cleaned)
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', cleaned)
    cleaned = cleaned.lower().strip()
    return re.sub(r'\s+', ' ', cleaned)

def preprocess_text(text: object) -> str:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(clean_text(text))
    tokens = [token for token in tokens if token not in stop_words and len(token) >= configs.minimum_token_length]
    return ' '.join(lemmatizer.lemmatize(token) for token in tokens)


def read_raw_dataset(dataset_name: str, raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir or configs.datasets_dir)
    path = raw_dir / f'{dataset_name}.csv'
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    missing_columns = [column for column in configs.expected_dataset_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f'{path.name} is missing required columns: {missing_columns}')
    df = df[configs.expected_dataset_columns].copy()
    df['storypoint'] = pd.to_numeric(df['storypoint'], errors='raise')
    df['source_index'] = df.index.astype(int)
    df['raw_text'] = df['title'].fillna('') + ' ' + df['description'].fillna('')
    return df


def split_df(df: pd.DataFrame, run_number: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = 42 + (run_number - 1) * 1000
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    total = len(shuffled)
    train_end = int(total * configs.train_ratio)
    val_end = int(total * (configs.train_ratio + configs.val_ratio))
    train = shuffled.iloc[:train_end].copy()
    val = shuffled.iloc[train_end:val_end].copy()
    test = shuffled.iloc[val_end:].copy()
    q1 = train['storypoint'].quantile(0.25)
    q3 = train['storypoint'].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    train = train[(train['storypoint'] >= lower) & (train['storypoint'] <= upper)].copy()
    for split_name, split_df in [('train', train), ('val', val), ('test', test)]:
        split_df['text_processed'] = split_df['raw_text'].map(preprocess_text)
        split_df['split'] = split_name
    return train, val, test


def prepare_dataset(dataset_name: str, output_dir: Path | None = None) -> list[Path]:
    output_dir = Path(output_dir or configs.prepared_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [
        output_dir / f'{dataset_name}_run{run_number:02d}.parquet'
        for run_number in range(1, configs.n_runs + 1)
    ]
    missing_paths = [path for path in output_paths if not path.exists()]
    if not missing_paths:
        return output_paths
    raw = read_raw_dataset(dataset_name)
    for output_path in missing_paths:
        run_number = int(output_path.stem.rsplit('_run', 1)[1])
        train, val, test = split_df(raw, run_number)
        combined = pd.concat([train, val, test], ignore_index=True)
        keep_columns = ['source_index', 'issuekey', 'storypoint', 'text_processed', 'split']
        combined[keep_columns].to_parquet(output_path, index=False)
    return output_paths


def prepare_all(raw_dir: Path | None = None, output_dir: Path | None = None) -> list[Path]:
    raw_dir = Path(raw_dir or configs.datasets_dir)
    output_dir = Path(output_dir or configs.prepared_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_names = [Path(path).stem for path in sorted(glob.glob(str(raw_dir / configs.default_dataset_glob)))]
    written = []
    for dataset_name in dataset_names:
        written.extend(prepare_dataset(dataset_name, output_dir=output_dir))
    return written


def read_run(dataset_name: str, run_number: int, prepared_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prepared_path = Path(prepared_path or configs.prepared_dir)
    path = prepared_path / f'{dataset_name}_run{run_number:02d}.parquet'
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    train = df[df['split'] == 'train'].drop(columns='split').reset_index(drop=True)
    val = df[df['split'] == 'val'].drop(columns='split').reset_index(drop=True)
    test = df[df['split'] == 'test'].drop(columns='split').reset_index(drop=True)
    return train, val, test


def list_dataset_names(prepared_path: Path | None = None) -> list[str]:
    prepared_path = Path(prepared_path or configs.prepared_dir)
    files = prepared_path.glob('*.parquet')
    names = {path.name.rsplit('_run', 1)[0] for path in files}
    return sorted(names)


def read_test_ids(dataset_name: str, run_number: int, prepared_path: Path | None = None) -> list[int]:
    _, _, test = read_run(dataset_name, run_number, prepared_path)
    return test['source_index'].astype(int).tolist()
