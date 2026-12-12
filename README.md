# Service Desk ML: �ண��� ����㧪� � �᪠ ����襭�� SLA

�祡�� end-to-end �஥�� �� ������� ���饭�� �孨�᪮� �����প�. �஥�� �����뢠�� ����� ���� �� <��吝��> ⠡���� �� �ࠢ����� ������� ॣ��ᨨ � �����䨪�樨.

> ����� ᨭ���᪨� � ���ந������� ����������� ����� ����㪮�. ������ ������᪨� ���饭��, ���ᮭ���� ����� � ����७��� ����� ࠡ�⮤�⥫�� �� �ᯮ�������.

## �����

- �����⮢��� �����: �ய�᪨, �㡫�����, ����� � ࠧ��த�� ��⥣�ਨ;
- ᪮�����஢��� �ਧ���� ��� ����㧪� � ᫮����� ���饭��;
- �ண����஢��� ��㤮������ �����প� `hours_support`;
- �業��� �� ����襭�� SLA `sla_breached`;
- �ࠢ���� ������ �� ⮫쪮 �� ����� ���ਪ�, �� � �� �ࠪ��� �訡��.

## ���࠭�� १�����

���ਪ� �⭮����� � 䨪�஢������ ��⮢��� ࠧ������ ᨭ���᪮�� ����� �� ����㪠.

| ����� | �⮣���� ������ | �᭮��� ���ਪ� |
|---|---|---|
| ������� `hours_support` | HuberRegressor | MAE **15,78 �**, RMSE **22,88 �**, R? **0,850** |
| �����䨪��� `sla_breached` | LogisticRegression, ��ண 0,585 | ROC-AUC **0,815**, F1 **0,623**, Recall **0,648** |

������� �������� ॣ���� ����� MAE 23,03 � � R? 0,750. ������� �������᪠� ॣ���� �� ��ண� 0,5 ����� F1 0,365 � ROC-AUC 0,723.

![�ࠢ����� ������� �����䨪�樨](assets/classification_results.png)

## �� ॠ��������

- `pandas` / `NumPy`: ������, ��㯯�஢�� � ���⪠;
- ��ࠡ�⪠ �ய�᪮�: ������� � KNNImputer;
- `ColumnTransformer`, `Pipeline`, one-hot encoding;
- ���� �� ��窨 楫���� ��६�����;
- ������஢����� train/test-ࠧ������;
- 5-fold cross-validation � ������ ����௠ࠬ��஢;
- LinearRegression, HuberRegressor, LogisticRegression � ��ॢ�� �襭��;
- ������ ��ண� �����䨪�樨 �� out-of-fold �ண�����;
- confusion matrix, ROC-�ਢ��, ������ ���⪮�;
- permutation importance � �।��⭠� �������� �訡��.

![�������� �ਧ�����](assets/model_improvements.png)

## �������

```text
.
��� notebooks/
�   ��� 01_data_preparation.ipynb
�   ��� 02_sla_prediction.ipynb
��� assets/
�   ��� classification_results.png
�   ��� model_improvements.png
�   ��� regression_results.png
�   ��� sla_by_department.png
��� data/README.md
��� MODEL_CARD.md
��� requirements.txt
```

## ��� ��ᬮ����

1. ��ன� ����㪨 ��אַ �� GitHub - ���᫥��� १����� � ��䨪� ��࠭���.
2. ��� ����୮�� ����᪠ ᮧ���� ���㦥��� Python 3.10+ � ��⠭���� ����ᨬ���:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
jupyter lab
```

## ��࠭�祭��

- ����� ᨭ���᪨�, ���⮬� ���ਪ� �� ����� �業��� ����⢠ �� ॠ���� ���饭���;
- �⤥�쭮�� production API � �����ਭ�� drift � �஥�� ���� ���;
- ��ண �����䨪�樨 �����࠭ ��� �祡��� ���⠭����, ��� ����� ᡠ����஢��� ����� �ࠡ��뢠��� � �ய�᪨.

## ����

�⥯�� ����મ� - ��㤥�� ���ࠢ����� ���ଠ樮���� ������᭮��, ������: AI/ML, ��⮬�⨧��� � �ਬ������ �� � ����ࡥ����᭮��.

