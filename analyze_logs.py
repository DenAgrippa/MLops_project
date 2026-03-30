#!/usr/bin/env python3
"""
Простой анализатор логов для A/B тестирования
Читает: 
  - ./logs/ab_test.log (Flask API запросы)
  - logs.log (PyCaret метрики обучения - опционально)
"""

import re
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

class LogAnalyzer:
    def __init__(self, ab_log_path='./logs/ab_test.log', pycaret_log_path='logs.log'):
        self.ab_log_path = Path(ab_log_path)
        self.pycaret_log_path = Path(pycaret_log_path)
        self.predictions_df = None
        self.training_metrics = {}
    
    def parse_ab_log(self):
        """Парсинг Flask логов с предсказаниями"""
        if not self.ab_log_path.exists():
            print(f"Файл не найден: {self.ab_log_path}")
            return None
        
        records = []
        
        # Регулярка для извлечения JSON из логов A/B Prediction
        pattern = r'A/B Prediction: (\{.*\})'
        
        with open(self.ab_log_path, 'r', encoding='utf-8') as f:
            for line in f:
                match = re.search(pattern, line)
                if match:
                    try:
                        data = json.loads(match.group(1))
                        records.append({
                            'timestamp': pd.to_datetime(data.get('timestamp')),
                            'model_type': data.get('model_type'),  # 'A' или 'B'
                            'model_version': data.get('model_version'),
                            'prediction': data.get('prediction'),
                            'traffic_split': data.get('traffic_split'),
                            # Извлекаем фичи для возможного анализа
                            'MedInc': data.get('features', {}).get('MedInc'),
                            'Population': data.get('features', {}).get('Population'),
                        })
                    except json.JSONDecodeError:
                        continue
        
        if not records:
            print("Не найдено записей A/B Prediction в логе")
            return None
        
        self.predictions_df = pd.DataFrame(records)
        print(f"Загружено {len(self.predictions_df)} предсказаний из ab_test.log")
        return self.predictions_df
    
    
    def basic_ab_analysis(self):
        """Базовый анализ A/B теста"""
        if self.predictions_df is None or self.predictions_df.empty:
            print("Нет данных для анализа")
            return None
        
        df = self.predictions_df.copy()
        
        print("\n" + "="*60)
        print("БАЗОВЫЙ АНАЛИЗ A/B ТЕСТА")
        print("="*60)
        
        # 1. Распределение трафика
        traffic = df['model_type'].value_counts()
        total = len(df)
        print(f"\nВсего запросов: {total}")
        for model, count in traffic.items():
            pct = count/total*100
            print(f"   Модель {model}: {count} запросов ({pct:.1f}%)")
        
        # 2. Статистика предсказаний
        print(f"\nСтатистика предсказаний:")
        for model_type in ['A', 'B']:
            model_data = df[df['model_type'] == model_type]
            if not model_data.empty:
                pred = model_data['prediction']
                print(f"\n   Модель {model_type}:")
                print(f"      Среднее: {pred.mean():.4f}")
                print(f"      Медиана: {pred.median():.4f}")
                print(f"      Std: {pred.std():.4f}")
                print(f"      Мин/Макс: {pred.min():.4f} / {pred.max():.4f}")
        
        # 3. Сравнение распределений (визуально)
        if len(df['model_type'].unique()) > 1:
            print(f"\nСравнение моделей:")
            
            # Тест Колмогорова-Смирнова для распределений
            data_a = df[df['model_type']=='A']['prediction']
            data_b = df[df['model_type']=='B']['prediction']
            
            if len(data_a) > 1 and len(data_b) > 1:
                ks_stat, ks_p = stats.ks_2samp(data_a, data_b)
                print(f"      KS-тест: stat={ks_stat:.4f}, p-value={ks_p:.4f}")
                print(f"      Распределения {'различаются' if ks_p < 0.05 else 'похожи'} (α=0.05)")
                
                # T-тест для средних
                t_stat, t_p = stats.ttest_ind(data_a, data_b)
                print(f"      T-тест: stat={t_stat:.4f}, p-value={t_p:.4f}")
                print(f"      Средние {'значимо различаются' if t_p < 0.05 else 'не различаются'} (α=0.05)")
        
        return {
            'total_requests': total,
            'traffic_distribution': traffic.to_dict(),
            'statistics': df.groupby('model_type')['prediction'].describe().to_dict()
        }
    
    def plot_results(self, output_path='ab_analysis.png'):
        """Визуализация результатов"""
        if self.predictions_df is None or self.predictions_df.empty:
            return
        
        df = self.predictions_df
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('A/B Test Analysis', fontsize=16, fontweight='bold')
        
        # 1. Распределение предсказаний по моделям
        if len(df['model_type'].unique()) > 1:
            for model_type in ['A', 'B']:
                data = df[df['model_type'] == model_type]['prediction']
                axes[0, 0].hist(data, alpha=0.5, label=f'Model {model_type}', bins=20, edgecolor='black')
            axes[0, 0].set_xlabel('Prediction Value')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].legend()
            axes[0, 0].set_title('Distribution of Predictions')
            axes[0, 0].grid(alpha=0.3)
        
        # 2. Предсказания во времени
        if 'timestamp' in df.columns and not df['timestamp'].isna().all():
            df_sorted = df.sort_values('timestamp')
            for model_type in ['A', 'B']:
                subset = df_sorted[df_sorted['model_type'] == model_type]
                axes[0, 1].plot(subset['timestamp'], subset['prediction'], 
                               marker='o', label=f'Model {model_type}', linestyle='-')
            axes[0, 1].set_xlabel('Time')
            axes[0, 1].set_ylabel('Prediction')
            axes[0, 1].legend()
            axes[0, 1].set_title('Predictions Over Time')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].grid(alpha=0.3)
        
        # 3. Box plot сравнения
        if len(df['model_type'].unique()) > 1:
            df.boxplot(column='prediction', by='model_type', ax=axes[1, 0])
            axes[1, 0].set_title('Prediction Comparison (Box Plot)')
            axes[1, 0].set_xlabel('Model')
            axes[1, 0].set_ylabel('Prediction Value')
        
        # 4. Статистика по трафику
        traffic_counts = df['model_type'].value_counts()
        axes[1, 1].pie(traffic_counts.values, labels=traffic_counts.index, 
                      autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Traffic Distribution')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Графики сохранены: {output_path}")
        plt.close()
    
    def generate_report(self):
        """Полный отчёт"""
        print("A/B TEST LOG ANALYZER")
        
        # Парсинг
        self.parse_ab_log()
        
        # Анализ
        results = self.basic_ab_analysis()
        
        # Визуализация
        if results:
            self.plot_results()
        
        return results


if __name__ == "__main__":
    analyzer = LogAnalyzer()
    analyzer.generate_report()