# MLOps Pipeline: Data Drift Detection & AutoML Retraining

Проект по предмету Автоматизаця машинного обучения
Автоматизированный пайплайн мониторинга дрейфа данных, переобучения моделей и A/B тестирования.

## Структура проекта

mlops_project/
├── data/
│   ├── reference_data.csv      # 70% данных (эталон)
│   └── current_data.csv        # 30% данных (с дрейфом)
├── dags/
│   └── drift_monitoring_dag.py # Airflow DAG
├── mlflow_db/
│   └── mlflow.db               # SQLite БД для MLflow
├── mlruns/
│   └── ...                     # Экперименты mlflow с артифактами
├── app.py                      # Flask A/B API
├── req.txt                     # Зависимости
├── README.md                   # Этот файл
├── logs.log                    # Логи Flask API
└── train_model.py              # AutoML обучение + регистрация

## Требования

Проект запускается под wsl2 на Python 3.11.15

## Apache Airflow

Проверка на data drift осуществляется с помощбю airflow dag. В случае обнаружения дрейфа данных запускается скрипт train_model.py

## AutoML с PyCaret и MLflow

PyCaret выполняет тестирование множества алгоритмов для решения задачи регрессии. При обучении выполняется кросс-валидация. Получившиеся модели сортируются по RMSE. Метрики всех моделей логируются в MLflow при помощи log_experiment=True. Лучшая модель записывается в MLflow Model Registry, веса сохраняются в artifacts.

# A/B Тестирование через Flask

Приложение Flask загуржает последние satging и production модели из Model Registry, распределяет запросы на инференс между этими моделями согласно настройкам.

Информация о запросах логируется в logs.log