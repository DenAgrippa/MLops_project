#!/usr/bin/env python3
from flask import Flask, request, jsonify
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
import random
import os

# --- КОНФИГУРАЦИЯ ---
MLFLOW_TRACKING_URI = 'sqlite:////root/mlops_project/MLops_project/mlflow_db/mlflow.db'
MODEL_NAME = 'california_housing_model'
LOG_FILE = './logs/ab_test.log'

# Настройка логирования
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- ИНИЦИАЛИЗАЦИЯ ---
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()

app = Flask(__name__)

# Глобальная переменная для доли трафика (по умолчанию 70/30)
TRAFFIC_CONFIG = {
    'model_a_percentage': 70,  # Production
    'model_b_percentage': 30,  # Staging
    'model_a': None,
    'model_b': None
}

# --- ЗАГРУЗКА МОДЕЛЕЙ ---
def load_models():
    """Загружает модели из MLflow Model Registry"""
    try:
        # Загружаем Production модель (версия A)
        prod_versions = client.get_latest_versions(MODEL_NAME, stages=['Production'])
        if prod_versions:
            prod_uri = f"models:/{MODEL_NAME}/Production"
            TRAFFIC_CONFIG['model_a'] = mlflow.sklearn.load_model(prod_uri)
            logger.info(f"OK! Загружена Production модель: v{prod_versions[0].version}")
        else:
            logger.warning("Production модель не найдена")
            TRAFFIC_CONFIG['model_a'] = None
        
        # Загружаем Staging модель (версия B)
        staging_versions = client.get_latest_versions(MODEL_NAME, stages=['Staging'])
        if staging_versions:
            staging_uri = f"models:/{MODEL_NAME}/Staging"
            TRAFFIC_CONFIG['model_b'] = mlflow.sklearn.load_model(staging_uri)
            logger.info(f"OK! Загружена Staging модель: v{staging_versions[0].version}")
        else:
            logger.warning("Staging модель не найдена")
            TRAFFIC_CONFIG['model_b'] = None
            
    except Exception as e:
        logger.error(f"!!!! Ошибка загрузки моделей: {e}")

# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ---
def choose_model():
    rand = random.randint(1, 100)
    if rand <= TRAFFIC_CONFIG['model_a_percentage']:
        return 'A', TRAFFIC_CONFIG['model_a']
    else:
        return 'B', TRAFFIC_CONFIG['model_b']

def log_prediction(model_version, features, prediction, model_type):
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'model_version': model_version,
        'model_type': model_type,  # 'A' (Production) или 'B' (Staging)
        'features': features,
        'prediction': float(prediction) if hasattr(prediction, '__iter__') else float(prediction),
        'traffic_split': f"{TRAFFIC_CONFIG['model_a_percentage']}/{TRAFFIC_CONFIG['model_b_percentage']}"
    }
    
    logger.info(f"A/B Prediction: {json.dumps(log_entry)}")
    return log_entry

def prepare_features(df, model):
    """
    Приводит входные данные к формату, ожидаемому моделью
    """
    # Получаем ожидаемые колонки из модели
    if hasattr(model, 'feature_names_in_'):
        expected_columns = model.feature_names_in_
    else:
        # Для PyCaret моделей
        expected_columns = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                           'Population', 'AveOccup', 'Latitude', 'Longitude']
    
    # Добавляем отсутствующие колонки
    # for col in expected_columns:
    #     if col not in df.columns:
    #         df[col] = 0
    
    # Удаляем лишние колонки (включая Unnamed: 0)
    df = df[[col for col in expected_columns if col in df.columns]]
    
    return df

# --- ENDPOINTS ---

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': {
            'production': TRAFFIC_CONFIG['model_a'] is not None,
            'staging': TRAFFIC_CONFIG['model_b'] is not None
        },
        'traffic_split': {
            'model_a_percentage': TRAFFIC_CONFIG['model_a_percentage'],
            'model_b_percentage': TRAFFIC_CONFIG['model_b_percentage']
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    A/B тестирование: случайное направление запроса на модель A или B
    """
    try:
        # Получаем данные из запроса
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': 'Missing features in request'}), 400
        
        features = data['features']
        
        # Преобразуем в DataFrame
        if isinstance(features, dict):
            df = pd.DataFrame([features])
        elif isinstance(features, list):
            df = pd.DataFrame(features)
        else:
            return jsonify({'error': 'Invalid features format'}), 400
        
        # Выбираем модель (A или B)
        model_type, model = choose_model()
        
        if model is None:
            return jsonify({
                'error': f'Model {model_type} not available',
                'available_models': {
                    'A': TRAFFIC_CONFIG['model_a'] is not None,
                    'B': TRAFFIC_CONFIG['model_b'] is not None
                }
            }), 503
        
        df = prepare_features(df, model)
        # Делаем предсказание
        prediction = model.predict(df)
        
        # Получаем версию модели
        if model_type == 'A':
            versions = client.get_latest_versions(MODEL_NAME, stages=['Production'])
            model_version = versions[0].version if versions else 'unknown'
        else:
            versions = client.get_latest_versions(MODEL_NAME, stages=['Staging'])
            model_version = versions[0].version if versions else 'unknown'
        
        # Логируем
        log_entry = log_prediction(
            model_version=model_version,
            features=features,
            prediction=prediction[0] if len(prediction) == 1 else prediction.tolist(),
            model_type=model_type
        )
        
        return jsonify({
            'prediction': float(prediction[0]) if len(prediction) == 1 else prediction.tolist(),
            'model_used': model_type,
            'model_version': model_version,
            'traffic_split': f"{TRAFFIC_CONFIG['model_a_percentage']}/{TRAFFIC_CONFIG['model_b_percentage']}",
            'timestamp': log_entry['timestamp']
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/traffic', methods=['GET', 'POST'])
def traffic_config():
    if request.method == 'GET':
        return jsonify({
            'model_a_percentage': TRAFFIC_CONFIG['model_a_percentage'],
            'model_b_percentage': TRAFFIC_CONFIG['model_b_percentage'],
            'model_a_available': TRAFFIC_CONFIG['model_a'] is not None,
            'model_b_available': TRAFFIC_CONFIG['model_b'] is not None
        })
    
    elif request.method == 'POST':
        try:
            data = request.get_json()
            
            if 'model_a_percentage' in data:
                new_a = data['model_a_percentage']
                new_b = 100 - new_a
                
                if 0 <= new_a <= 100:
                    TRAFFIC_CONFIG['model_a_percentage'] = new_a
                    TRAFFIC_CONFIG['model_b_percentage'] = new_b
                    logger.info(f"Traffic updated: A={new_a}%, B={new_b}%")
                    
                    return jsonify({
                        'status': 'success',
                        'model_a_percentage': new_a,
                        'model_b_percentage': new_b,
                        'message': f'Traffic split updated to {new_a}/{new_b}'
                    })
                else:
                    return jsonify({'error': 'Percentage must be between 0 and 100'}), 400
            else:
                return jsonify({'error': 'Missing model_a_percentage'}), 400
                
        except Exception as e:
            logger.error(f"Traffic config error: {e}")
            return jsonify({'error': str(e)}), 500

@app.route('/reload_models', methods=['POST'])
def reload_models():
    """Перезагрузка моделей из Registry"""
    try:
        load_models()
        return jsonify({
            'status': 'success',
            'message': 'Models reloaded',
            'models': {
                'production': TRAFFIC_CONFIG['model_a'] is not None,
                'staging': TRAFFIC_CONFIG['model_b'] is not None
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# --- ЗАПУСК ---
if __name__ == '__main__':
    logger.info("Starting A/B Testing API...")
    load_models()
    logger.info(f"Traffic split: A={TRAFFIC_CONFIG['model_a_percentage']}%, B={TRAFFIC_CONFIG['model_b_percentage']}%")
    app.run(host='0.0.0.0', port=5001, debug=True)