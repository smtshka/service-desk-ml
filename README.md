# Service Desk ML

[Русский](#русский) · [English](#english)

## Русский

Учебный проект по машинному обучению: прогнозирование трудоёмкости технической поддержки и риска нарушения SLA. Используются синтетические данные, а не реальные обращения работодателя.

### Результаты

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

### Setup

```bash
python -m venv .venv
python -m pip install -r requirements.txt
jupyter lab
```

Activate the virtual environment before installing dependencies. This is an educational prototype, not a production service. Metrics are reported from the saved project documentation and have not been independently reproduced in this update.
