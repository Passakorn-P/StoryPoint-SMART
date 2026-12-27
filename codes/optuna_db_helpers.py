# ==================================================================
# optuna_db_helpers.py
# -----------------------------------------------------------------------------
# Project  : TF-IDF Reconsidered for Story Point Estimation: An Empirical Evaluation Against Sequential Deep Learning
# Purpose  : Database connectivity and storage helpers for Optuna to support 
#            parallelized hyperparameter optimization.
# ==================================================================

# StoryPoint-SMART Optuna storage helpers.
from __future__ import annotations

import os
import threading
import time
import urllib.parse
from pathlib import Path

from typing import Any

if __package__:
    from . import configs
else:
    import configs


def storage_url() -> str | None:
    return configs.get_storage_url()


def use_shared_storage() -> bool:
    return configs.use_shared_storage()


def _postgres_connect(target_database: str | None = None):
    try:
        import psycopg2
    except ImportError as error:
        raise RuntimeError('psycopg2-binary is required for PostgreSQL-backed Optuna storage.') from error
    parsed = urllib.parse.urlparse(configs.get_storage_url() or '')
    if parsed.scheme not in {'postgres', 'postgresql'}:
        raise ValueError('PostgreSQL backend requires STORYPOINT_SMART_OPTUNA_POSTGRES_URL.')
    settings = {
        'dbname': target_database or parsed.path.lstrip('/'),
        'user': parsed.username,
        'password': parsed.password,
        'host': parsed.hostname,
        'port': parsed.port or 5432,
    }
    if not settings['dbname']:
        raise ValueError('PostgreSQL Optuna URL must include a database name.')
    return psycopg2.connect(**settings)


def create_study(study_name: str, shared: bool | None = None, load_if_exists: bool = False) -> Any:
    import optuna
    if shared is None:
        shared = use_shared_storage()
    return optuna.create_study(
        direction='minimize',
        study_name=study_name if shared else None,
        storage=storage_url() if shared else None,
        load_if_exists=load_if_exists if shared else False,
        pruner=optuna.pruners.HyperbandPruner(),
    )


def delete_study(study_name: str) -> bool:
    if not use_shared_storage():
        return False
    try:
        import optuna
        optuna.delete_study(study_name=study_name, storage=storage_url())
        return True
    except KeyError:
        return False
    except Exception as error:
        raise RuntimeError(f'Unable to delete Optuna study {study_name!r}.') from error


def fast_delete_study(study_name: str) -> bool:
    if configs.storage_backend != 'postgres':
        return delete_study(study_name)
    connection = _postgres_connect()
    try:
        cursor = connection.cursor()
        cursor.execute('SELECT study_id FROM studies WHERE study_name = %s;', (study_name,))
        row = cursor.fetchone()
        if row is None:
            cursor.close()
            return False
        study_id = row[0]
        child_tables = [
            'trial_intermediate_values',
            'trial_values',
            'trial_params',
            'trial_user_attributes',
            'trial_system_attributes',
        ]
        for table_name in child_tables:
            cursor.execute(
                f'DELETE FROM {table_name} WHERE trial_id IN (SELECT trial_id FROM trials WHERE study_id = %s);',
                (study_id,),
            )
        cursor.execute('DELETE FROM trials WHERE study_id = %s;', (study_id,))
        for table_name in ['study_directions', 'study_user_attributes', 'study_system_attributes']:
            cursor.execute(f'DELETE FROM {table_name} WHERE study_id = %s;', (study_id,))
        cursor.execute('DELETE FROM studies WHERE study_id = %s;', (study_id,))
        connection.commit()
        cursor.close()
        return True
    except Exception as error:
        connection.rollback()
        raise RuntimeError(f'Unable to fast-delete PostgreSQL Optuna study {study_name!r}.') from error
    finally:
        connection.close()


def fast_recreate() -> None:
    if configs.storage_backend == 'memory':
        return
    if configs.storage_backend == 'sqlite':
        sqlite_file = Path(configs.sqlite_path).expanduser()
        sqlite_file.parent.mkdir(parents=True, exist_ok=True)
        if sqlite_file.exists():
            sqlite_file.unlink()
        return
    if configs.storage_backend != 'postgres':
        raise ValueError(f'Unsupported Optuna backend: {configs.storage_backend}')
    parsed = urllib.parse.urlparse(configs.get_storage_url() or '')
    database_name = parsed.path.lstrip('/')
    if not database_name:
        raise ValueError('PostgreSQL Optuna URL must include a database name.')
    admin_connection = _postgres_connect('postgres')
    try:
        from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

        admin_connection.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = admin_connection.cursor()
        cursor.execute(
            'SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid();',
            (database_name,),
        )
        cursor.fetchall()
        for _ in range(20):
            cursor.execute('SELECT count(*) FROM pg_stat_activity WHERE datname = %s;', (database_name,))
            if cursor.fetchone()[0] == 0:
                break
            time.sleep(0.5)
        try:
            cursor.execute(f'DROP DATABASE IF EXISTS "{database_name}" WITH (FORCE);')
        except Exception:
            cursor.execute(f'DROP DATABASE IF EXISTS "{database_name}";')
        owner = parsed.username
        if owner:
            cursor.execute(f'CREATE DATABASE "{database_name}" WITH OWNER = "{owner}";')
        else:
            cursor.execute(f'CREATE DATABASE "{database_name}";')
        cursor.close()
    except Exception as error:
        raise RuntimeError(f'Unable to recreate PostgreSQL Optuna database {database_name!r}.') from error
    finally:
        admin_connection.close()


def create_indexes() -> None:
    if configs.storage_backend != 'postgres':
        return
    connection = _postgres_connect()
    try:
        cursor = connection.cursor()
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_trials_study_id ON trials (study_id);')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_trial_params_trial_id ON trial_params (trial_id);')
        connection.commit()
        cursor.close()
    except Exception as error:
        connection.rollback()
        raise RuntimeError('Unable to create PostgreSQL Optuna indexes.') from error
    finally:
        connection.close()


def patience_callback(patience_value: int | None = None):
    import optuna
    wait_for = patience_value or configs.patience
    lock = threading.Lock()

    def callback(study, trial) -> None:
        with lock:
            if 'best_value' not in study.user_attrs:
                study.set_user_attr('best_value', study.best_value)
                study.set_user_attr('best_trial_number', trial.number)
                return
            best_value = study.user_attrs['best_value']
            best_trial_number = study.user_attrs.get('best_trial_number', trial.number)
            if study.best_value < best_value - 1e-6:
                study.set_user_attr('best_value', study.best_value)
                study.set_user_attr('best_trial_number', trial.number)
            elif trial.number - best_trial_number >= wait_for:
                study.stop()

    return callback


def dispose_study(study: Any | None) -> None:
    if study is None:
        return
    try:
        study._storage._backend.engine.dispose()
    except Exception:
        try:
            study._storage.engine.dispose()
        except Exception:
            return
