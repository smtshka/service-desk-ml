# Service Desk ML

[Русский](#русский) · [English](#english)

## Русский

Учебный проект по машинному обучению: прогнозирование трудоёмкости технической поддержки и риска нарушения SLA. Используются синтетические данные, а не реальные обращения работодателя.

### Воспроизводимый baseline

В исходных `.ipynb` при проверке обнаружены повреждённые символы и некорректный JSON. Они сохранены как архив; для полного восстановления нужны исходные файлы. Отдельный AI-assisted baseline [reproduce.py](reproduce.py) использует схожий генератор синтетических данных, фиксированный seed 42 и модели HuberRegressor/LogisticRegression. Он не воспроизводит исторические результаты один в один.

```bash
python -m pip install -r requirements-baseline.txt
python reproduce.py
```

Проверено на Python 3.13.5: 280 тестовых строк (20% от 1400), MAE 15,247; R² 0,887; ROC-AUC 0,789; F1 0,592; Recall 0,659. Порог классификации 0,5. Метрики получены запуском отдельного baseline, а не оригинальных ноутбуков.

### Архивные результаты (не воспроизведены)

| Задача | Модель | Метрики |
|---|---|---|
| Регрессия | HuberRegressor | MAE 15,778; RMSE 22,883; R² 0,850 |
| Классификация | LogisticRegression | ROC-AUC 0,815; F1 0,623; Recall 0,648 |

![Результаты классификации](assets/classification_results.png)

### Содержание

- [Подготовка данных](notebooks/01_data_preparation.ipynb)
- [Обучение и оценка моделей](notebooks/02_sla_prediction.ipynb)
- [Карточка моделей](MODEL_CARD.md)
- [Описание данных](data/README.md)

Применяются pandas, NumPy, scikit-learn, Pipeline, ColumnTransformer, кросс-валидация и подбор гиперпараметров.

## English

Educational machine learning project for service desk workload regression and SLA breach classification using synthetic data.

Reported held-out metrics: Huber regression R² = 0.850; logistic regression ROC-AUC = 0.815 and F1 = 0.623.

### Reproducible baseline

The archived notebooks have encoding/JSON issues in the retrieved copies. Their historical results were not reproduced. A separate AI-assisted baseline with a new seed and simplified preprocessing can be run with:

```bash
python -m venv .venv
# Activate the virtual environment before installing dependencies.
python -m pip install -r requirements-baseline.txt
python reproduce.py
```

Verified locally with Python 3.13.5: 280 test rows, MAE 15.247, R² 0.887, ROC-AUC 0.789, F1 0.592, recall 0.659. These are new baseline results, not archived metrics.

Activate the virtual environment before installing dependencies. This is an educational prototype, not a production service. Metrics are reported from the saved project documentation and have not been independently reproduced in this update.
