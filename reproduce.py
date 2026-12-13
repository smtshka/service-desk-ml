"""Clean, independent synthetic-data baseline; not a replay of archived metrics."""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.metrics import f1_score, mean_absolute_error, r2_score, roc_auc_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42


def generate_support(seed=SEED, n=1400):
    rng = np.random.default_rng(seed)
    means = np.array([[-1.4, -1.2, -1.8, -1.3, a, b] for a, b in [(-1.1, -1.8), (1.1, 1.8)]] +
                     [[1.4, 1.2, 1.8, 1.3, a, b] for a, b in [(-1.1, -1.8), (1.1, 1.8)]])
    corr = np.eye(6)
    corr[0, 1] = corr[1, 0] = 0.45
    corr[2, 3] = corr[3, 2] = 0.35
    z = means[rng.integers(0, 4, n)] + 0.55 * (rng.normal(size=(n, 6)) @ np.linalg.cholesky(corr).T)
    u = norm.cdf(z)

    def q(col, lo, hi, log=False):
        if log:
            return np.exp(np.log(lo) + u[:, col] * (np.log(hi) - np.log(lo)))
        return lo + u[:, col] * (hi - lo)

    employees = q(0, 8, 800, True).round()
    servers = q(1, 2, 220, True).round()
    tickets = q(2, 20, 2400, True).round()
    monthly = q(3, 80000, 4500000, True).round(-2)
    remote = q(4, 0.05, 0.95)
    cpu = q(5, 15, 92)
    reply = np.clip(4 + 0.35*z[:, 2] + 0.8*z[:, 4] + rng.normal(0, 0.7, n), 0.4, 48)
    downtime = np.clip(np.exp(0.4 + 0.45*z[:, 1] + 0.25*z[:, 5] + rng.normal(0, 0.25, n)), 0.1, 40)
    fail = np.clip(0.08 + 0.04*z[:, 5] + 0.03*z[:, 2] + rng.normal(0, 0.02, n), 0.01, 0.45)
    nps = np.clip(8.2 - 0.9*z[:, 4] - 0.4*z[:, 2] + rng.normal(0, 0.6, n), 1, 10)
    contract, channel = rng.integers(0, 3, n), rng.integers(0, 3, n)
    hours = np.maximum(5, 12 + 0.045*tickets + 1.6*reply + 2.2*downtime + 0.03*employees +
                       np.array([22, 6, -12])[contract] + np.array([14, 0, -9])[channel] + rng.normal(0, 16, n))
    logit = -2.7 + 0.15*reply + 0.12*downtime + 3.2*fail + 0.02*(cpu-40) + np.array([1.15, 0.1, -0.95])[contract] + np.array([0.75, 0, -0.55])[channel]
    sla = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(dict(employees=employees, servers=servers, tickets_month=tickets, monthly_rub=monthly,
                           remote_share=remote, cpu_load=cpu, reply_hours=reply, downtime_hours=downtime,
                           fail_rate=fail, nps=nps, contract=np.array(['basic', 'standard', 'premium'])[contract],
                           channel=np.array(['phone', 'email', 'portal'])[channel], hours_support=hours, sla_breached=sla))
    for col, rate in {'nps': .14, 'reply_hours': .10, 'downtime_hours': .09, 'tickets_month': .08,
                      'employees': .07, 'contract': .12, 'channel': .11}.items():
        df.loc[rng.choice(n, int(rate*n), replace=False), col] = np.nan
    return df


def pipeline(model):
    numeric = ['employees', 'servers', 'tickets_month', 'monthly_rub', 'remote_share', 'cpu_load',
               'reply_hours', 'downtime_hours', 'fail_rate', 'nps']
    categorical = ['contract', 'channel']
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numeric),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical),
    ])
    return Pipeline([('prep', prep), ('model', model)])


def main():
    df = generate_support()
    train, test = train_test_split(df, test_size=.2, random_state=SEED, stratify=df.sla_breached)
    x_train = train.drop(columns=['hours_support', 'sla_breached'])
    x_test = test.drop(columns=['hours_support', 'sla_breached'])
    reg = pipeline(HuberRegressor(max_iter=2000)).fit(x_train, train.hours_support)
    cls = pipeline(LogisticRegression(max_iter=2000, class_weight='balanced')).fit(x_train, train.sla_breached)
    pred = reg.predict(x_test)
    probs = cls.predict_proba(x_test)[:, 1]
    labels = (probs >= .5).astype(int)
    result = dict(seed=SEED, test_rows=len(test), mae=mean_absolute_error(test.hours_support, pred),
                  r2=r2_score(test.hours_support, pred), roc_auc=roc_auc_score(test.sla_breached, probs),
                  f1=f1_score(test.sla_breached, labels), recall=recall_score(test.sla_breached, labels))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
