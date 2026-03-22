#!/usr/bin/env python3
"""
AutoML обучение + Регистрация модели в MLflow Model Registry
"""
import os
import pandas as pd
import numpy as np

# --- НАСТРОЙКА БЭКЕНДА MLFLOW (SQLite для Model Registry) ---
MLFLOW_DIR = '/root/mlops_project/MLops_project/mlflow_db'
os.makedirs(MLFLOW_DIR, exist_ok=True)

DB_PATH = f'{MLFLOW_DIR}/mlflow.db'
TRACKING_URI = f'sqlite:///{DB_PATH}'
os.environ['MLFLOW_TRACKING_URI'] = TRACKING_URI

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(TRACKING_URI)

from pycaret.regression import setup, compare_models, finalize_model, save_model, predict_model
import mlflow.sklearn
from datetime import datetime

# --- КОНФИГУРАЦИЯ ---
DATA_PATH = '/root/mlops_project/MLops_project/data'
# MODEL_PATH = '/root/mlops_project/MLops_project/models/'
EXPERIMENT_NAME = 'california_housing_automl'
MODEL_NAME = 'california_housing_model'

# os.makedirs(MODEL_PATH, exist_ok=True)

# --- ЗАГРУЗКА ДАННЫХ ---
train_data = pd.read_csv(f'{DATA_PATH}/reference_data.csv')
target = 'MedHouseVal'

mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient()

setup_config = {
    'data': train_data,
    'target': target,
    'train_size': 0.8,
    'normalize': True,
    'verbose': False,
    'log_experiment': True,
    'experiment_name': EXPERIMENT_NAME,
    'html': False,
    'n_jobs': -1,
}

setup(**setup_config)

# --- ОБУЧЕНИЕ ---
best_model = compare_models(sort='RMSE', n_select=1, fold=3)
final_model = finalize_model(best_model)

# --- МЕТРИКИ ---
from pycaret.regression import pull
metrics = pull()
rmse = float(metrics['RMSE'].values[0])
mae = float(metrics['MAE'].values[0])
r2 = float(metrics['R2'].values[0])

print(f"\nМетрики модели:")
print(f"   RMSE: {rmse:.4f}")
print(f"   MAE: {mae:.4f}")
print(f"   R²: {r2:.4f}")

# --- СОХРАНЕНИЕ МОДЕЛИ ---
# timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
# model_filename = f'{MODEL_PATH}/best_model_{timestamp}'
# save_model(final_model, model_filename)
# print(f"\nМодель сохранена: {model_filename}.pkl")

# --- РЕГИСТРАЦИЯ В MLFLOW ---
active_run = mlflow.active_run()

if active_run:
    run_id = active_run.info.run_id

    # import mlflow.pyfunc
    # mlflow.pyfunc.save_model(path=model_filename, python_model=final_model)
    
    # Теперь регистрируем из run
    model_uri = f"runs:/{run_id}/model"
    print(f"   Model URI: {model_uri}")
    
    model_version = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    print(f"Зарегистрирована версия: {model_version.version}")

    mlflow.sklearn.log_model(
        sk_model=final_model,
        artifact_path='model',
        registered_model_name=MODEL_NAME
    )
   
    stage = "Staging"  
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=model_version.version,
        stage=stage
    )
    print(f"Стадия установлена: {stage}")

# --- ИТОГИ ---
print("\n" + "="*60)
print("МОДЕЛЬ ЗАРЕГИСТРИРОВАНА В MLFLOW MODEL REGISTRY")
print("="*60)
print(f"   Имя модели: {MODEL_NAME}")
print(f"   Версия: {model_version.version if 'model_version' in locals() else 'N/A'}")
print(f"   Стадия: {stage if 'stage' in locals() else 'N/A'}")
print(f"   RMSE: {rmse:.4f}")
print("="*60)

if mlflow.active_run():
    mlflow.end_run()

print("mlflow ui --port 5000 --backend-store-uri sqlite:////root/mlops_project/MLops_project/mlflow_db/mlflow.db")