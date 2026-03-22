from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator, BranchPythonOperator
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from scipy import stats
import subprocess
import os

# --- КОНФИГУРАЦИЯ ---
DATA_PATH = '/root/mlops_project/MLops_project/data'
REF_FILE = 'reference_data.csv'
CURR_FILE = 'current_data.csv'
PSI_THRESHOLD = 0.2

# --- ФУНКЦИИ ---

def calculate_psi(expected, actual, buckets=10):
    breakpoints = np.quantile(np.concatenate([expected, actual]), np.linspace(0, 1, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3: return 0
    
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]
    
    epsilon = 1e-5
    expected_percents = (expected_counts + epsilon) / len(expected)
    actual_percents = (actual_counts + epsilon) / len(actual)
    
    psi = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    return psi

def check_drift(**context):
    base_path = os.path.abspath(DATA_PATH)
    ref_path = os.path.join(base_path, REF_FILE)
    curr_path = os.path.join(base_path, CURR_FILE)

    print(f"Loading data from {ref_path} and {curr_path}")
    
    try:
        ref_df = pd.read_csv(ref_path)
        curr_df = pd.read_csv(curr_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        # Если CSV нет, пробуем Parquet (для гибкости)
        try:
            ref_df = pd.read_parquet(ref_path.replace('.csv', '.parquet'))
            curr_df = pd.read_parquet(curr_path.replace('.csv', '.parquet'))
        except:
            raise e

    drift_detected = False
    drift_report = {}

    # Проверяем все числовые колонки
    numeric_cols = ref_df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        psi = calculate_psi(ref_df[col].values, curr_df[col].values)
        drift_report[col] = psi
        print(f"Feature {col}: PSI = {psi:.4f}")
        
        if psi > PSI_THRESHOLD:
            drift_detected = True
    
    # Сохраняем результат в XCom для ветвления
    context['ti'].xcom_push(key='drift_detected', value=drift_detected)
    context['ti'].xcom_push(key='drift_report', value=drift_report)
    
    return drift_detected

def decide_branch(**context):
    ti = context['ti']
    drift_detected = ti.xcom_pull(key='drift_detected', task_ids='check_drift_task')
    
    if drift_detected:
        return 'retrain_model_task'
    else:
        return 'no_action_task'

def retrain_model(**context):
    print("DRIFT DETECTED! Starting AutoML retraining pipeline...")
    
    # Путь к скрипту обучения
    train_script = '/root/mlops_project/MLops_project/train_model.py'
    
    try:
        # Запускаем скрипт
        result = subprocess.run(
            ['python', train_script],
            capture_output=True,
            text=True,
            timeout=600  # 10 минут максимум
        )
            
    except subprocess.TimeoutExpired:
        raise Exception("Training timed out (>10 minutes)")
    except Exception as e:
        raise Exception(f"Training error: {str(e)}")
    # Здесь была бы логика обучения модели
    print("Model retrained successfully.")

def no_action(**context):
    print("No significant drift detected. Model is stable.")

# --- ОПРЕДЕЛЕНИЕ DAG ---

default_args = {
    'owner': 'den',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'mlops_drift_monitoring',
    default_args=default_args,
    description='Check data drift and trigger retraining',
    schedule='@daily',  # Или None для ручного запуска
    catchup=False,
)

# Задачи
load_and_check = PythonOperator(
    task_id='check_drift_task',
    python_callable=check_drift,
    dag=dag,
)

branching = BranchPythonOperator(
    task_id='branching_decision',
    python_callable=decide_branch,
    dag=dag,
)

retrain = PythonOperator(
    task_id='retrain_model_task',
    python_callable=retrain_model,
    dag=dag,
)

no_action = PythonOperator(
    task_id='no_action_task',
    python_callable=no_action,
    dag=dag,
)

# Зависимости
load_and_check >> branching >> [retrain, no_action]