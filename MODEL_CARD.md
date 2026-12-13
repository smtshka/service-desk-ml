# Model Card / Карточка моделей

## Русский

Назначение: прогнозирование трудоёмкости поддержки и классификация риска нарушения SLA на синтетических данных. Итоговая тестовая выборка — 280 записей; доля положительного класса — 31,4%.

| Модель | Метрики |
|---|---|
| HuberRegressor | MAE 15,778; RMSE 22,883; R² 0,850 |
| DecisionTreeRegressor | MAE 18,437; RMSE 25,711; R² 0,811 |
| LogisticRegression | Accuracy 0,754; Precision 0,600; Recall 0,648; F1 0,623; ROC-AUC 0,815 |
| DecisionTreeClassifier | Accuracy 0,754; Precision 0,623; Recall 0,545; F1 0,582; ROC-AUC 0,769 |

Порог логистической регрессии 0,585 выбран по out-of-fold прогнозам обучающей выборки. Перед применением на реальных данных необходима дополнительная валидация.

## English

Educational regression and classification models trained on synthetic service desk data. The reported test set contains 280 records, with a positive class rate of 31.4%. The logistic regression threshold is 0.585. See the table above for reported metrics.

Limitations: synthetic-to-real gap, potential data drift and unequal costs of false positives and false negatives. Not validated for production use.

## Independent baseline / Независимый baseline

`reproduce.py` is an AI-assisted reconstruction of a similar synthetic-data task, with seed 42, train/test split 80/20, median imputation fitted on training only, one-hot encoding and fixed 0.5 classification threshold. The original notebook metrics above are archived and were not reproduced. The new run yielded R² 0.887, ROC-AUC 0.789, MAE 15.247, F1 0.592 and recall 0.659. These values are not directly comparable because the generator and preprocessing differ. Features such as reply time and downtime may only be known after a request arrives: a true early-warning model must define a prediction timestamp and exclude unavailable features. No real-world validation or commercial impact is claimed.
