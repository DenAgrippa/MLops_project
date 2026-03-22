# MLOps Pipeline: Data Drift Detection & AutoML Retraining

Проект по предмету Автоматизаця машинного обучения
Автоматизированный пайплайн мониторинга дрейфа данных, переобучения моделей и A/B тестирования.

## Структура проекта

```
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
```

## Требования

Проект запускается под wsl2 на Python 3.11.15

## Apache Airflow

Проверка на data drift осуществляется с помощбю airflow dag. В случае обнаружения дрейфа данных запускается скрипт train_model.py
<img width="2245" height="1408" alt="image" src="https://github.com/user-attachments/assets/2068e1be-443d-4f2b-9791-3eb9898674de" />


## AutoML с PyCaret и MLflow

PyCaret выполняет тестирование множества алгоритмов для решения задачи регрессии. При обучении выполняется кросс-валидация. Получившиеся модели сортируются по RMSE. Метрики всех моделей логируются в MLflow при помощи log_experiment=True. Лучшая модель записывается в MLflow Model Registry, веса сохраняются в artifacts.
<img width="2245" height="1408" alt="image" src="https://github.com/user-attachments/assets/e05bd5e6-db0e-4519-a0c1-7fb21c718dea" />

<img width="2226" height="1394" alt="image" src="https://github.com/user-attachments/assets/942c3a0c-215a-4ada-9c6f-395686219028" />


# A/B Тестирование через Flask

Приложение Flask загуржает последние satging и production модели из Model Registry, распределяет запросы на инференс между этими моделями согласно настройкам.

Информация о запросах логируется в logs.log
