# Service Desk ML

[Русский](#русский) · [English](#english)

## Русский

Учебный проект по машинному обучению: прогноз трудозатрат технической поддержки и риска нарушения SLA. Все данные синтетические.

### Запуск

```bash
python -m pip install -r requirements-baseline.txt
python reproduce.py
```

`reproduce.py` — отдельный baseline, подготовленный с помощью ИИ на похожем генераторе данных (seed 42). Это не точная копия исходных ноутбуков.

### Результаты baseline

Python 3.13.5, 280 тестовых записей из 1400.

| Модель | Метрики |
|---|---|
| HuberRegressor | MAE 15,247; R² 0,887 |
| LogisticRegression | ROC-AUC 0,789; F1 0,592; Recall 0,659 |

Порог классификации — 0,5.

### Учебные материалы

- [Подготовка данных](notebooks/01_data_preparation.ipynb)
- [Обучение моделей](notebooks/02_sla_prediction.ipynb)
- [Карточка моделей](MODEL_CARD.md)
- [Описание данных](data/README.md)

В архивных ноутбуках использованы pandas, NumPy, scikit-learn, Pipeline, ColumnTransformer и кросс-валидация. При чтении копий обнаружены проблемы с кодировкой и JSON. Исходные результаты (R² 0,850 и ROC-AUC 0,815) повторно не воспроизведены и отделены от нового baseline в карточке моделей.

![Архивные результаты классификации](assets/classification_results.png)

## English

Educational ML experiments for service desk workload regression and SLA breach classification using synthetic data.

Run the separate AI-assisted baseline with:

```bash
python -m pip install -r requirements-baseline.txt
python reproduce.py
```

Recorded baseline results: R² 0.887, MAE 15.247, ROC-AUC 0.789, F1 0.592, recall 0.659 on 280 test rows. The archived notebooks have encoding/JSON issues in the retrieved copies; their original metrics have not been reproduced. See [MODEL_CARD.md](MODEL_CARD.md) for details.
